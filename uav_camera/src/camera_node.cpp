// uav_camera: onboard camera -> sensor_msgs/Image (bgr8) for uav_vision_dectect.
//
// source:
//   "/dev/video0" or "0"     USB / V4L2 camera (fourcc, width, height, fps applied to the device)
//   "<path>.mp4|.avi|.mkv|.mov|.webm"  video file test source: played at the file's own frame rate, once
//                            (loop:=true repeats it); frames keep the file's size, width/height are not applied
//   "libcamera"              Raspberry Pi CSI camera through GStreamer libcamerasrc (width, height, fps)
//   anything containing '!'  a full GStreamer pipeline ending in appsink, used as is
//
// Frames are grabbed in their own thread and published as soon as they arrive. header.stamp is the
// grab time, so the detector's image_latency_s only has to cover the sensor exposure + driver delay.
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

class CameraNode : public rclcpp::Node
{
public:
    CameraNode() : Node("uav_camera")
    {
        source_    = declare_parameter("source", std::string("/dev/video0"));
        width_     = static_cast<int>(declare_parameter("width", 1280));
        height_    = static_cast<int>(declare_parameter("height", 720));
        fps_       = static_cast<int>(declare_parameter("fps", 30));
        fourcc_    = declare_parameter("fourcc", std::string("MJPG"));   // V4L2 only; "" = driver default
        topic_     = declare_parameter("topic", std::string("/camera/image"));
        frame_id_  = declare_parameter("frame_id", std::string("camera"));
        flip_      = static_cast<int>(declare_parameter("flip", -2));   // -2 none, else cv::flip code (-1, 0, 1)
        reopen_s_  = declare_parameter("reopen_s", 1.0);
        loop_      = declare_parameter("loop", false);   // video file source only
        // Sensor mode asked from the camera (V4L2 / libcamera); width/height stay the PUBLISHED size. Equal unless a
        // lens model is rectified: e.g. IMX477 capture 4056x3040 -> central 1280x720 pinhole view
        cap_w_     = static_cast<int>(declare_parameter("capture_width", int64_t(width_)));
        cap_h_     = static_cast<int>(declare_parameter("capture_height", int64_t(height_)));
        // "" = the lens is already a pinhole; "equidistant" = fisheye r = f*theta (IMX477 160 deg lens), "kannala" = calibrated,
        // remapped to a virtual pinhole camera so the detector / guidance pinhole maths stay valid
        lens_      = declare_parameter("lens", std::string(""));
        lens_diag_fov_deg_ = declare_parameter("lens_diag_fov_deg", 160.0);   // across the sensor diagonal
        out_focal_px_      = declare_parameter("out_focal_px", 0.0);          // virtual pinhole f; 0 = f of the lens
        // lens "kannala": OpenCV fisheye model from scripts/calibrate_fisheye.py, theta_d = theta (1 + k1 th^2 + ..),
        // r = f theta_d about (cx, cy); the values belong to a calib_width x calib_height sensor mode and are
        // scaled when the node captures a binned / cropped-to-same-FOV mode of another size
        calib_w_  = (int)declare_parameter("lens_calib_width", int64_t(0));
        calib_h_  = (int)declare_parameter("lens_calib_height", int64_t(0));
        calib_f_  = declare_parameter("lens_f_px", 0.0);
        calib_cx_ = declare_parameter("lens_cx", 0.0);
        calib_cy_ = declare_parameter("lens_cy", 0.0);
        calib_k_  = declare_parameter("lens_k", std::vector<double>{0.0, 0.0, 0.0, 0.0});
        // source "libcamera" only: libcamerasrc control properties, space separated "name=value" pairs, e.g.
        // "ae-enable=false exposure-time=3000 analogue-gain=6.0" (fixed short exposure against motion blur).
        // Names are the libcamera controls in kebab case; list them with `gst-inspect-1.0 libcamerasrc`.
        controls_  = declare_parameter("libcamera_controls", std::string(""));
        if (!controls_ok(controls_)) {
            RCLCPP_ERROR(get_logger(), "libcamera_controls '%s' ignored: only 'name=value' pairs of letters, digits, "
                         "'-', '.', '_' separated by spaces are accepted", controls_.c_str());
            controls_.clear();
        }

        // Best effort, depth 1: the detector only wants the newest frame (same QoS as its subscription)
        pub_ = create_publisher<sensor_msgs::msg::Image>(topic_, rclcpp::QoS(rclcpp::KeepLast(1)).best_effort());
        // OpenCV's GStreamer open() can block without returning (missing libcamerasrc, camera busy or
        // unplugged): report it instead of staying silent
        watchdog_ = create_wall_timer(std::chrono::seconds(1), [this] {
            const double since = opening_since_.load();
            if (since > 0.0 && now_s() - since > 5.0)
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                    "camera open blocked for %.0f s: check the source (%s); for libcamera: "
                    "gst-inspect-1.0 libcamerasrc, cam --list", now_s() - since, source_.c_str());
        });
        worker_ = std::thread([this] { run(); done_ = true; });
    }

    // Stop the grab thread; false when it is stuck in the driver and could not be joined
    bool stop(double timeout_s)
    {
        stop_ = true;
        const double t0 = now_s();
        while (!done_ && now_s() - t0 < timeout_s) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (!done_) return false;
        if (worker_.joinable()) worker_.join();
        return true;
    }

    ~CameraNode() override
    {
        if (!done_ && worker_.joinable()) worker_.detach();   // stuck in the driver: main() exits the process
        else if (worker_.joinable()) worker_.join();
    }

private:
    static double now_s()
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // The controls string is pasted into a GStreamer pipeline: accept nothing but "name=value" tokens
    static bool controls_ok(const std::string& s)
    {
        std::istringstream in(s);
        std::string tok;
        while (in >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 == tok.size()) return false;
            for (const char c : tok)
                if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '=' || c == '-' || c == '.' || c == '_'))
                    return false;
            if (tok.find('=', eq + 1) != std::string::npos) return false;
        }
        return true;
    }

    std::string pipeline() const
    {
        if (source_ == "libcamera") {
            std::ostringstream p;
            p << "libcamerasrc " << controls_ << " ! video/x-raw,width=" << cap_w_ << ",height=" << cap_h_
              << ",framerate=" << fps_ << "/1 ! videoconvert ! video/x-raw,format=BGR"
              << " ! appsink drop=true max-buffers=1 sync=false";
            return p.str();
        }
        return source_;
    }

    bool open()
    {
        cap_.release();
        opening_since_ = now_s();
        struct Clear { std::atomic<double>& v; ~Clear() { v = 0.0; } } clear{opening_since_};
        if (is_video_file()) {
            cap_.open(source_, cv::CAP_FFMPEG);
            if (!cap_.isOpened()) return false;
            const double f = cap_.get(cv::CAP_PROP_FPS);
            file_period_ = std::chrono::duration<double>(1.0 / (f > 1.0 ? f : 30.0));
            next_frame_ = std::chrono::steady_clock::now();
            RCLCPP_INFO(get_logger(), "video file %s opened: %.0fx%.0f @ %.1f fps -> %s%s", source_.c_str(),
                        cap_.get(cv::CAP_PROP_FRAME_WIDTH), cap_.get(cv::CAP_PROP_FRAME_HEIGHT), f,
                        topic_.c_str(), loop_ ? " (loop)" : "");
            return true;
        }
        const bool gst = source_ == "libcamera" || source_.find('!') != std::string::npos;
        if (gst) {
            const std::string p = pipeline();
            RCLCPP_INFO(get_logger(), "opening GStreamer pipeline: %s", p.c_str());
            cap_.open(p, cv::CAP_GSTREAMER);
        } else {
            const bool index = !source_.empty() && source_.find_first_not_of("0123456789") == std::string::npos;
            if (index) cap_.open(std::stoi(source_), cv::CAP_V4L2);
            else cap_.open(source_, cv::CAP_V4L2);
            if (cap_.isOpened()) {
                if (fourcc_.size() == 4)
                    cap_.set(cv::CAP_PROP_FOURCC,
                             cv::VideoWriter::fourcc(fourcc_[0], fourcc_[1], fourcc_[2], fourcc_[3]));
                cap_.set(cv::CAP_PROP_FRAME_WIDTH, cap_w_);
                cap_.set(cv::CAP_PROP_FRAME_HEIGHT, cap_h_);
                cap_.set(cv::CAP_PROP_FPS, fps_);
                cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);   // no queue of old frames in the driver
            }
        }
        if (!cap_.isOpened()) return false;
        RCLCPP_INFO(get_logger(), "camera %s opened: %.0fx%.0f @ %.1f fps -> %s", source_.c_str(),
                    cap_.get(cv::CAP_PROP_FRAME_WIDTH), cap_.get(cv::CAP_PROP_FRAME_HEIGHT),
                    cap_.get(cv::CAP_PROP_FPS), topic_.c_str());
        return true;
    }

    void run()
    {
        cv::Mat frame;
        int frames = 0;
        auto t_report = std::chrono::steady_clock::now();
        bool warned_size = false;
        while (!stop_ && rclcpp::ok()) {
            if (!cap_.isOpened() && !open()) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "camera %s not available, retrying",
                                     source_.c_str());
                std::this_thread::sleep_for(std::chrono::duration<double>(reopen_s_));
                continue;
            }
            if (is_video_file()) {
                next_frame_ += std::chrono::duration_cast<std::chrono::steady_clock::duration>(file_period_);
                std::this_thread::sleep_until(next_frame_);
            }
            if (!cap_.read(frame) || frame.empty()) {
                if (is_video_file() && !loop_) {
                    RCLCPP_INFO(get_logger(), "video %s ended", source_.c_str());
                    cap_.release();
                    while (!stop_ && rclcpp::ok()) std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    break;
                }
                if (is_video_file()) { cap_.set(cv::CAP_PROP_POS_FRAMES, 0); continue; }
                RCLCPP_WARN(get_logger(), "camera read failed, reopening");
                cap_.release();
                continue;
            }
            const rclcpp::Time stamp = now();
            if (frame.channels() == 1) cv::cvtColor(frame, frame, cv::COLOR_GRAY2BGR);
            else if (frame.channels() == 4) cv::cvtColor(frame, frame, cv::COLOR_BGRA2BGR);
            if (flip_ != -2) cv::flip(frame, frame, flip_);
            if (lens_ == "equidistant" || lens_ == "kannala") rectify(frame);
            if (!warned_size && (frame.cols != width_ || frame.rows != height_)) {
                // The detector and guidance take image size and focal length from their params:
                // a different real size shifts every line-of-sight angle
                RCLCPP_WARN(get_logger(), "camera delivers %dx%d, configured %dx%d: set width/height (and the "
                            "camera profile) to the real size", frame.cols, frame.rows, width_, height_);
                warned_size = true;
            }

            auto msg = std::make_unique<sensor_msgs::msg::Image>();
            msg->header.stamp = stamp;
            msg->header.frame_id = frame_id_;
            msg->height = static_cast<uint32_t>(frame.rows);
            msg->width = static_cast<uint32_t>(frame.cols);
            msg->encoding = "bgr8";
            msg->is_bigendian = 0;
            msg->step = static_cast<uint32_t>(frame.cols * 3);
            const size_t bytes = static_cast<size_t>(msg->step) * frame.rows;
            msg->data.resize(bytes);
            if (frame.isContinuous()) {
                std::memcpy(msg->data.data(), frame.data, bytes);
            } else {
                for (int r = 0; r < frame.rows; ++r)
                    std::memcpy(msg->data.data() + r * msg->step, frame.ptr(r), msg->step);
            }
            pub_->publish(std::move(msg));

            ++frames;
            const auto t = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(t - t_report).count();
            if (dt >= 5.0) {
                RCLCPP_INFO(get_logger(), "camera %.1f fps (%dx%d)", frames / dt, frame.cols, frame.rows);
                frames = 0;
                t_report = t;
            }
        }
        cap_.release();
    }

    // Equidistant fisheye -> virtual pinhole of width_ x height_ (same optical centre, focal out_focal_px_).
    // Lens focal in px: the diagonal image radius covers lens_diag_fov_deg / 2 (r = f * theta).
    void rectify(cv::Mat& frame)
    {
        if (map_x_.empty() || map_src_ != frame.size()) {
            const bool kannala = lens_ == "kannala";
            if (kannala && (calib_w_ <= 0 || calib_h_ <= 0 || calib_f_ <= 0.0 || calib_k_.size() != 4)) {
                RCLCPP_ERROR(get_logger(), "lens kannala needs lens_calib_width/height, lens_f_px, lens_cx/cy and 4 lens_k");
                return;
            }
            const double half_diag = 0.5 * std::hypot(frame.cols, frame.rows);
            const double sc = kannala ? static_cast<double>(frame.cols) / calib_w_ : 1.0;   // calibrated mode -> this one
            const double f_src = kannala ? calib_f_ * sc : half_diag / (0.5 * lens_diag_fov_deg_ * M_PI / 180.0);
            const double f_out = out_focal_px_ > 0.0 ? out_focal_px_ : f_src;
            const double cx = kannala ? calib_cx_ * sc : 0.5 * frame.cols;
            const double cy = kannala ? calib_cy_ * sc : 0.5 * frame.rows;
            if (kannala && std::abs(static_cast<double>(frame.rows) / calib_h_ - sc) > 0.01)
                RCLCPP_WARN(get_logger(), "frame %dx%d has another aspect than the calibrated %dx%d: recalibrate this mode",
                            frame.cols, frame.rows, calib_w_, calib_h_);
            map_x_.create(height_, width_, CV_32F);
            map_y_.create(height_, width_, CV_32F);
            for (int v = 0; v < height_; ++v)
                for (int u = 0; u < width_; ++u) {
                    const double x = (u + 0.5 - 0.5 * width_) / f_out, y = (v + 0.5 - 0.5 * height_) / f_out;
                    const double r = std::hypot(x, y);
                    double k = f_src;                                                // R / r, R = f_src * theta_d
                    if (r > 1e-9) {
                        const double th = std::atan(r), t2 = th * th;
                        const double td = kannala
                            ? th * (1.0 + t2 * (calib_k_[0] + t2 * (calib_k_[1] + t2 * (calib_k_[2] + t2 * calib_k_[3]))))
                            : th;
                        k = f_src * td / r;
                    }
                    map_x_.at<float>(v, u) = static_cast<float>(cx + x * k - 0.5);
                    map_y_.at<float>(v, u) = static_cast<float>(cy + y * k - 0.5);
                }
            map_src_ = frame.size();
            RCLCPP_INFO(get_logger(), "lens %s %.0f deg diag: source %dx%d f=%.1f px -> %dx%d pinhole f=%.1f "
                        "px (HFOV %.1f deg)", lens_.c_str(), lens_diag_fov_deg_, frame.cols, frame.rows, f_src, width_, height_,
                        f_out, 2.0 * std::atan(0.5 * width_ / f_out) * 180.0 / M_PI);
        }
        cv::Mat out;
        cv::remap(frame, out, map_x_, map_y_, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        frame = out;
    }

    bool is_video_file() const
    {
        static const char* ext[] = {".mp4", ".avi", ".mkv", ".mov", ".webm"};
        for (const char* e : ext) {
            const std::string x(e);
            if (source_.size() > x.size() && source_.compare(source_.size() - x.size(), x.size(), x) == 0) return true;
        }
        return false;
    }
    bool loop_ = false;
    int cap_w_ = 1280, cap_h_ = 720;
    std::string lens_;
    double lens_diag_fov_deg_ = 160.0, out_focal_px_ = 0.0;
    int calib_w_ = 0, calib_h_ = 0;
    double calib_f_ = 0.0, calib_cx_ = 0.0, calib_cy_ = 0.0;
    std::vector<double> calib_k_;
    cv::Mat map_x_, map_y_;
    cv::Size map_src_;
    std::chrono::duration<double> file_period_{1.0 / 30.0};
    std::chrono::steady_clock::time_point next_frame_;
    std::string source_, fourcc_, topic_, frame_id_, controls_;
    int width_, height_, fps_, flip_;
    double reopen_s_;
    cv::VideoCapture cap_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_;
    rclcpp::TimerBase::SharedPtr watchdog_;
    std::thread worker_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> done_{false};
    std::atomic<double> opening_since_{0.0};
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<CameraNode>();
    rclcpp::spin(node);
    const bool clean = node->stop(2.0);
    rclcpp::shutdown();
    if (!clean) {
        // The grab thread is blocked inside the camera driver and cannot be joined
        std::fprintf(stderr, "uav_camera: grab thread blocked in the driver, exiting without join\n");
        std::_Exit(0);
    }
    return 0;
}
