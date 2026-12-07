# Recorta cada foto con los mismos modelos de Google que usa la web (MediaPipe, Apache 2.0) y la guarda como PNG con transparencia.
# Uso: python lab/prep.py data/raw data/prep
import os, sys, urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image
SRC, DST = sys.argv[1], sys.argv[2]
SITE = os.environ.get('WI_SITE', 'https://whatif-arch.com')
os.makedirs('engine', exist_ok=True)
model = 'engine/deeplab_v3.tflite'
if not os.path.exists(model):
    urllib.request.urlretrieve(SITE + '/media/wi-bloques/deeplab_v3.tflite', model)
seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(base_options=mpt.BaseOptions(model_asset_path=model), output_category_mask=True))
CLS = {'persona': [15], 'niño': [15], 'árbol': [16], 'planta': [16], 'coche': [7, 6, 14], 'bici': [2, 14], 'silla': [9], 'mesa': [11], 'sofá': [18], 'perro': [12, 8]}
n = 0
for tipo in os.listdir(SRC):
    src = os.path.join(SRC, tipo)
    if not os.path.isdir(src) or tipo not in CLS:
        continue
    dst = os.path.join(DST, tipo); os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        out = os.path.join(dst, os.path.splitext(f)[0] + '.png')
        if os.path.exists(out):
            continue
        try:
            im = Image.open(os.path.join(src, f)).convert('RGB')
            if max(im.size) > 1400:
                im.thumbnail((1400, 1400))
            arr = np.asarray(im)
            r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
            cat = r.category_mask.numpy_view()
            m = np.isin(cat, CLS[tipo])
            if m.mean() < 0.03:  # sin objeto claro: fuera
                continue
            ys, xs = np.where(m); pad = 8
            y0, y1, x0, x1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad), max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
            rgba = np.dstack([arr, (m * 255).astype(np.uint8)])[y0:y1, x0:x1]
            Image.fromarray(rgba, 'RGBA').save(out); n += 1
        except Exception as e:
            print('salto', f, e)
print('recortes nuevos:', n)
