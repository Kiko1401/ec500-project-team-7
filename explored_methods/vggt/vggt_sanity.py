"""Sanity check: VGGT depth confidence on a folder of images, bf16 vs fp32."""
import glob, sys
import numpy as np, torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

model = VGGT.from_pretrained('facebook/VGGT-1B').to('cuda').eval()
for folder in sys.argv[1:]:
    paths = sorted(glob.glob(folder + '/*.png') + glob.glob(folder + '/*.jpg'))[:16]
    imgs = load_and_preprocess_images(paths).to('cuda')
    for name, ctx in [('bf16', torch.autocast('cuda', dtype=torch.bfloat16)), ('fp32', torch.autocast('cuda', enabled=False))]:
        with torch.no_grad(), ctx:
            p = model(imgs)
        c = p['depth_conf'][0].float().cpu().numpy()
        print(folder.split('/')[-2] if folder.endswith('images') else folder.split('/')[-1], name, len(paths), 'conf pct 10/50/90:', np.percentile(c, [10, 50, 90]).round(2), 'img range', imgs.min().item(), imgs.max().item())
