"""Render exported PDFs with Poppler, then assemble readable review sheets."""
from pathlib import Path
import subprocess,hashlib,json
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent
POPPLER=Path('C:/Users/nickl/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe')
QA=ROOT/'visual_qa';QA.mkdir(exist_ok=True)
RENDERS=QA/'pdf_renders';RENDERS.mkdir(exist_ok=True)
pdfs=sorted((ROOT/'figures/results').glob('*.pdf'))+sorted((ROOT/'learning_curves/plots').glob('*.pdf'))
records=[]
for i,path in enumerate(pdfs,1):
    stem=('learning_' if 'learning_curves' in path.parts else 'result_')+path.stem
    prefix=RENDERS/stem
    stamp=prefix.with_suffix('.json')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if not prefix.with_suffix('.png').is_file() or not stamp.is_file() or json.loads(stamp.read_text())['pdf_sha256']!=digest:
        subprocess.run([str(POPPLER),'-f','1','-singlefile','-r','120','-png',str(path),str(prefix)],check=True,capture_output=True)
        stamp.write_text(json.dumps({'pdf_sha256':digest}),encoding='utf-8')
    records.append((path.stem,prefix.with_suffix('.png')))
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
for start in range(0,len(records),6):
    sheet=Image.new('RGB',(2000,1800),'white');draw=ImageDraw.Draw(sheet)
    for index,(name,path) in enumerate(records[start:start+6]):
        with Image.open(path) as source:tile=source.convert('RGB');tile.thumbnail((980,550))
        x=(index%2)*1000;y=(index//2)*600
        sheet.paste(tile,(x+(1000-tile.width)//2,y+32));draw.text((x+10,y+5),name,fill='black',font=font)
    sheet.save(QA/f'pdf_contact_{start//6+1:02}.png')
print(json.dumps({'pdfs_rendered':len(records),'sheets':(len(records)+5)//6,'qa':str(QA)}))
