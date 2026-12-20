"""Recreate the corpus from government sources. Run only on request; originals are bundled."""
import urllib.request, hashlib, json, re, argparse
from pathlib import Path
from lxml import html
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
from xml.sax.saxutils import escape
import fitz
from PIL import Image

BASE='https://www.priv.gc.ca'
DATA=Path(__file__).resolve().parent/'dataset'
FILES={
'pipeda_self_assessment.pdf':('/media/1966/pipeda_sa_tool_200807_e.pdf','Official historical regulatory self-assessment tool'),
'pipeda_speaking_notes.pdf':('/media/4895/bus_notes_eng.pdf','Official presentation speaking notes'),
'privacy_guide_business.pdf':('/media/2038/guide_org_e.pdf','Official guide for businesses'),
'meaningful_consent.jpg':('/media/4949/info_mc_eng.jpg','Official meaningful consent infographic'),
'accountability.txt':('/en/privacy-topics/privacy-laws-in-canada/the-personal-information-protection-and-electronic-documents-act-pipeda/p_principle/principles/p_accountability','Official web content extracted to UTF-8'),
'privacy_policy_tips.pdf':('/en/privacy-topics/privacy-for-businesses/appropriate-handling-of-personal-information/collecting-personal-information-and-consent/pp_info_201310/','Official web fact sheet converted to short PDF; original page is HTML'),
}
def get(url):
    req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
    with urllib.request.urlopen(req,timeout=45) as r:return r.read()
def extract(raw):
    tree=html.fromstring(raw); main=tree.xpath('//main')[0]
    # Primary article starts at main heading; stop at related content.
    lines=[]
    for n in main.xpath('.//h1|.//h2|.//h3|.//p|.//li'):
        t=' '.join(n.text_content().split())
        if not t:continue
        if t.lower().startswith(('more about accountability','related content','learn more','date modified','share this')):break
        if n.tag=='li' and n.xpath('.//li'):
            # Keep parent lead-in only; nested bullets follow separately.
            t=' '.join(' '.join(n.xpath('./text()')).split())
        if t:lines.append(t)
    return lines
def main(local=False):
    DATA.mkdir(exist_ok=True)
    for name,(path,kind) in FILES.items():
        p=DATA/name;url=BASE+path
        if p.exists() and p.stat().st_size>0:continue
        if name in ('accountability.txt','privacy_policy_tips.pdf'):
            if local:
                src=DATA.parent.parent/('accountability.html' if name.endswith('txt') else 'privacy_tips.html')
                raw=src.read_bytes()
            else:raw=get(url)
            lines=extract(raw)
            if name.endswith('.txt'):
                p.write_text('\n\n'.join(lines)+f'\n\nSource: {url}\nOffice of the Privacy Commissioner of Canada.',encoding='utf-8')
            else:
                st=getSampleStyleSheet()
                story=[Paragraph(escape(lines[0]),st['Title']),Paragraph('Office of the Privacy Commissioner of Canada | Web fact sheet converted to PDF for coursework.',st['Italic'])]
                for ln in lines[1:]:
                    story.extend([Paragraph(escape(ln),st['BodyText']),Spacer(1,6)])
                story.append(Paragraph('Source: '+escape(url),st['BodyText']))
                SimpleDocTemplate(str(p),pagesize=letter,rightMargin=40,leftMargin=40,topMargin=40,bottomMargin=40).build(story)
        else:p.write_bytes(get(url))
    records=[]
    for name,(path,kind) in FILES.items():
        p=DATA/name;b=p.read_bytes(); record={'filename':name,'url':BASE+path,'provenance':kind,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'publisher':'Office of the Privacy Commissioner of Canada'}
        if p.suffix=='.pdf':
            with fitz.open(p) as d:record['pages']=len(d)
        elif p.suffix=='.jpg':
            with Image.open(p) as im:record['pixels']=list(im.size)
        records.append(record)
    (DATA/'manifest.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(records,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--local',action='store_true');a=p.parse_args();main(a.local)
