#!/usr/bin/env bash
# OS qayta o'rnatishdan oldin repo'dan TASHQARIDAGI kerakli narsalarni arxivlaydi.
# Usage: bash scripts/backup_before_wipe.sh <maqsad-papka> [--with-secrets]
#   --with-secrets  ~/.ssh va ~/.config/uav_telegram.env ni ham qo'shadi
#                   (arxivni faqat shifrlangan/ishonchli joyda saqlang!)
set -euo pipefail

DEST="${1:-}"; [[ -n "$DEST" ]] || { sed -n '2,6p' "$0"; exit 1; }
WITH_SECRETS=0; [[ "${2:-}" == "--with-secrets" ]] && WITH_SECRETS=1

mkdir -p "$DEST"
OUT="$DEST/drone-backup-$(date +%Y%m%d).tar.gz"
cd "$HOME"

# HOME'ga nisbatan yo'llar (tar -C ~ bilan tiklanadi)
CANDIDATES=(
  "Desktop/Projects/models"                 # aerial_s_v1.pt (params.yaml: aerial_pt_path)
  "yolo_retrain"
  ".gitconfig"
  "Desktop/Projects/Autonomous-Intercept-Drone/logs"
  "Desktop/Projects/Autonomous-Intercept-Drone/docker/.env"
)
if [[ $WITH_SECRETS -eq 1 ]]; then
  CANDIDATES+=(".ssh" ".config/uav_telegram.env")
fi

FOUND=()
for p in "${CANDIDATES[@]}"; do
  if [[ -e "$p" ]]; then FOUND+=("$p"); echo "[+] $p"; else echo "[-] topilmadi: $p"; fi
done
[[ ${#FOUND[@]} -gt 0 ]] || { echo "Zaxiralanadigan narsa topilmadi"; exit 1; }

umask 077
tar czf "$OUT" "${FOUND[@]}"
echo; echo "Tayyor: $OUT ($(du -h "$OUT" | cut -f1))"
echo "Eslatma: ~/.venvs arxivlanmaydi (hajmi katta), requirements dan qayta o'rnatiladi."
[[ $WITH_SECRETS -eq 1 ]] && echo "DIQQAT: arxivda SSH kalit va Telegram token bor."
exit 0
