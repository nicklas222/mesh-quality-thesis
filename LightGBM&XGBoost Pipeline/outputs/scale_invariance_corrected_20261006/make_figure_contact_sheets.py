"""Build inspection sheets from the newly generated scientific figures."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
paths = sorted((root / 'figures/results').glob('*.png'))
font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
for offset in range(0, len(paths), 9):
    sheet = Image.new('RGB', (1800, 1500), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths[offset:offset + 9]):
        tile = Image.open(path).convert('RGB')
        tile.thumbnail((590, 460))
        x, y = (index % 3) * 600, (index // 3) * 500
        sheet.paste(tile, (x + (600 - tile.width) // 2, y + 26))
        draw.text((x + 5, y + 3), path.stem, fill='black', font=font)
    destination = root / f'figure_contact_sheet_{offset // 9 + 1}.png'
    sheet.save(destination)
    print(destination)
