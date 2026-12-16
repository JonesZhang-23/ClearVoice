"""Produce a local, metrics-only presentation without embedding any personal audio."""
from zipfile import ZipFile, ZIP_DEFLATED
from io import BytesIO
from lxml import etree as ET
from voice import ROOT

def personalize(result):
    before, after = result['before'], result['after']
    which = '个人噪声与朗读' if result['with_voice'] else '个人环境噪声'
    lines = {
        0:'用自己的录音检验微调效果',
        1:'将留出的环境声与语音混合，对原模型和个人模型使用相同的 128 条测试混音',
        2:which,
        3:'按时间划分训练、验证和测试集。',
        4:'用训练段微调 5 轮，保留末段',
        5:'作独立测试，输入信噪比为 0 dB。',
        6:'测试集 SI-SDR',
        7:f'微调前　{before:.2f} dB',
        8:f'微调后　{after:.2f} dB',
        9:f'变化量　{after-before:+.2f} dB',
        10:'本机实测。测试使用同一环境的不同时间段，结论限于本次录音。'
    }
    buf=BytesIO()
    with ZipFile(ROOT/'slides/ClearVoice_答辩版.pptx') as src, ZipFile(buf,'w',ZIP_DEFLATED) as dst:
        for name in src.namelist():
            data=src.read(name)
            if name in ('ppt/slides/slide9.xml','ppt/notesSlides/notesSlide9.xml'):
                doc=ET.fromstring(data)
                runs=doc.findall('.//{*}t')
                if name.startswith('ppt/slides/'):
                    if len(runs)!=11:
                        raise ValueError('请使用项目附带的原版 PPT 作为模板')
                    for i,text in lines.items():
                        runs[i].text=text
                else:
                    runs[1].text=(f'最后我加入了{which}。在保留的测试混音上，SI-SDR 从 {before:.2f} 变为 {after:.2f} 分贝。'
                                  '我只对本次录音报告这个结果。要判断能否推广，还得换房间重新测。谢谢。')
                    runs[-1].text='runs/adaptation.json'
                data=ET.tostring(doc,encoding='UTF-8',xml_declaration=True,standalone=True)
            dst.writestr(name,data)
    return buf.getvalue()

