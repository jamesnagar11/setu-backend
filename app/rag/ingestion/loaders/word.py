"""Map OOXML body content, including nested tables and drawings, to DOM regions."""

from html import escape
import re
from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from .html import extract_html


def read_word(path, url):
    doc = Document(path)

    seen = set()

    def body(container):
        html = []
        levels = []
        for item in container.iter_inner_content():
            if isinstance(item, Table):
                html.extend("</li></ul>" for _ in levels)
                levels.clear()
                html.append("<table>")
                for row in item.rows:
                    html.append("<tr>")
                    for cell in row.cells:
                        tag = "th" if row._tr.xpath("./w:trPr/w:tblHeader") else "td"
                        html.append(f"<{tag}>{body(cell)}</{tag}>")
                    html.append("</tr>")
                html.append("</table>")
                continue
            if not isinstance(item, Paragraph):
                continue
            numbering = item._p.xpath("./w:pPr/w:numPr")
            is_list = numbering or item.style.name.startswith("List")
            if is_list:
                values = item._p.xpath("./w:pPr/w:numPr/w:ilvl/@w:val")
                depth = int(values[0]) if values else 0
                while levels and depth < levels[-1]:
                    html.append("</li></ul>")
                    levels.pop()
                if levels and levels[-1] == depth:
                    html.append("</li><li>")
                else:
                    html.append("<ul><li>")
                    levels.append(depth)
            else:
                html.extend("</li></ul>" for _ in levels)
                levels.clear()
            heading = re.fullmatch(r"Heading (\d+)", item.style.name)
            tag = f"h{min(6, int(heading[1]))}" if heading else "p"
            if not is_list:
                html.append(f"<{tag}>")
            for node in item._p.iter():
                if node.tag == qn("w:t"):
                    html.append(escape(node.text or ""))
                    seen.add(node)
                elif node.tag == qn("w:hyperlink"):
                    rid = node.get(qn("r:id"))
                    if rid and rid in doc.part.rels:
                        target = escape(doc.part.rels[rid].target_ref, quote=True)
                        html.append(f'<a href="{target}"></a>')
                elif node.tag == qn("a:blip"):
                    rid = node.get(qn("r:embed"))
                    if rid and rid in doc.part.rels:
                        part = doc.part.rels[rid].target_part.partname
                        html.append(
                            f'<img src="#part={escape(str(part), quote=True)}" alt="Embedded figure">'
                        )
                elif node.tag in (qn("w:br"), qn("w:tab")):
                    html.append(" ")
            if not is_list:
                html.append(f"</{tag}>")
        html.extend("</li></ul>" for _ in levels)
        return "".join(html)

    markup = body(doc)
    _, blocks, links = extract_html("<main>" + markup + "</main>", url)
    for para in doc.element.body.xpath(".//w:p"):
        remaining = [
            node for node in para.xpath(".//w:t") if node not in seen and node.text
        ]
        if remaining:
            blocks.append(
                dict(
                    kind="layout",
                    text="".join(n.text for n in remaining),
                    path=[],
                    source_ref=para.getroottree().getpath(para),
                    fallback_reason="unclaimed OOXML text",
                )
            )
            seen.update(remaining)
    return doc.core_properties.title or url, blocks, links
