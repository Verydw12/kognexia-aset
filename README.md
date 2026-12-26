# kognexia-aset
Aset karakter Kognexia Bot (maskot channel KOGNEXIA).

## Cara pakai
Perlu Python 3, numpy, opencv-python-headless, dan ffmpeg.

    git clone https://github.com/Verydw12/kognexia-aset
    cd kognexia-aset
    pip install numpy opencv-python-headless

| Perintah | Hasil |
|---|---|
| `python3 rig/pose.py hasil.mp4` | Animasi pose utuh: jelaskan, pegang HP, kaget (cara utama) |
| `python3 rig/klip.py hasil.mp4 klip1.mp4 klip2.mp4 --suara vo.mp3` | Gabung klip video latar hijau, suara opsional |
| `python3 rig/gerak.py` | Eksperimen boneka potong (masih terlihat kaku) |

## Isi folder
- `sumber/`  gambar asli latar hijau (pose besar dan `urut_*` untuk frame antara)
- `pose/`    enam pose utuh lama + manifest.json
- `bagian/`  potongan tubuh
- `rig/`     skrip animasi

Aturan karakter: tulisan hoodie selalu **KOGNEXIA**, jangan dicerminkan, jangan diwarnai ulang.

Karakter ini milik channel KOGNEXIA. Tidak untuk dipakai ulang tanpa izin.
