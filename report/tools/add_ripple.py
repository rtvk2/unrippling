import re
import sys
import zipfile

src, dst = sys.argv[1], sys.argv[2]
TRANS = (
    '<mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
    '<mc:Choice xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main" Requires="p14">'
    '<p:transition spd="slow" p14:dur="1800"><p14:ripple/></p:transition>'
    '</mc:Choice>'
    '<mc:Fallback><p:transition spd="slow"><p:fade/></p:transition></mc:Fallback>'
    '</mc:AlternateContent>'
)
zin = zipfile.ZipFile(src)
zout = zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED)
n = 0
for item in zin.infolist():
    data = zin.read(item.filename)
    if re.fullmatch(r"ppt/slides/slide\d+\.xml", item.filename):
        s = data.decode("utf-8")
        assert "</p:clrMapOvr>" in s, item.filename
        s = s.replace("</p:clrMapOvr>", "</p:clrMapOvr>" + TRANS, 1)
        data = s.encode("utf-8")
        n += 1
    zout.writestr(item, data)
zout.close()
print("ripple added to", n, "slides")
