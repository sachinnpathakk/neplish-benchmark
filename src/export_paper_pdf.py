"""
export_paper_pdf.py
Generates a publication-grade Neplish_Bench_Research_Paper.pdf using fpdf2.
Features:
- Clean running headers on pages > 1 (suppressed on title page)
- Non-colliding page margins
- Non-breaking tables (prevents row splitting across page boundaries)
- Embedded high-DPI charts with centered captions
- Renders display LaTeX equations ($$...$$) via matplotlib mathtext into crisp PNGs
- Normalizes inline LaTeX math ($...$) into clean, readable notation
Run: python3 src/export_paper_pdf.py
"""

from fpdf import FPDF
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hashlib
import re
import os

BASE_DIR   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PAPER_PATH = os.path.join(BASE_DIR, 'docs', 'Neplish_Bench_Research_Paper_Draft.md')
OUT_PATH   = os.path.join(BASE_DIR, 'docs', 'Neplish_Bench_Research_Paper.pdf')
EQ_DIR     = os.path.join(BASE_DIR, 'docs', 'figures', 'equations')

os.makedirs(EQ_DIR, exist_ok=True)


class PaperPDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_y(10)
        self.set_font('Helvetica', 'I', 7.5)
        self.set_text_color(130, 130, 130)
        self.cell(0, 5, 'Neplish-Bench: Evaluating Code-Mixed Romanized Nepali Across Lightweight Language Models', align='C')
        self.set_draw_color(220, 220, 220)
        self.line(self.l_margin, 16, self.w - self.r_margin, 16)
        self.set_y(self.t_margin)
        self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-12)
        self.set_font('Helvetica', '', 8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 6, f'Page {self.page_no()}', align='C')


def render_equation_png(latex_expr):
    """Render a display LaTeX expression to a tight, high-DPI PNG using matplotlib mathtext."""
    h = hashlib.md5(latex_expr.encode('utf-8')).hexdigest()[:10]
    out_png = os.path.join(EQ_DIR, f'eq_{h}.png')

    fig = plt.figure(figsize=(7.5, 0.9), dpi=300)
    fig.patch.set_facecolor('white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')

    # matplotlib mathtext supports \text{...} only via \mathrm{...}
    expr = latex_expr.strip()
    expr = expr.replace(r'\text{', r'\mathrm{')
    # \quad -> explicit spacing
    expr = expr.replace(r'\quad', r'\;\;\;\;')

    ax.text(0.5, 0.5, f'${expr}$', fontsize=12.5, ha='center', va='center', color='#111111')
    fig.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.08, facecolor='white')
    plt.close(fig)
    return out_png


def clean_inline_math(text):
    """Convert inline LaTeX ($...$) and symbols into clean Latin-1 readable notation."""
    def repl(match):
        m = match.group(1)
        m = re.sub(r'\\frac\{([^}]+)\}\{([^}]+)\}', r'(\1) / (\2)', m)
        m = re.sub(r'\\text\{([^}]+)\}', r'\1', m)
        m = m.replace(r'\bar{P}_e', 'P_e')
        m = m.replace(r'\bar{P}', 'P_bar')
        m = m.replace(r'\kappa', 'kappa')
        m = m.replace(r'\le', '<=')
        m = m.replace(r'\ge', '>=')
        m = m.replace(r'\in', 'in')
        m = m.replace(r'\_', '_')
        m = m.replace(r'\%', '%')
        m = m.replace(r'\{', '{').replace(r'\}', '}')
        return m

    text = re.sub(r'\$([^$]+)\$', repl, text)
    return text


def clean(line):
    line = clean_inline_math(line)
    line = re.sub(r'\*\*(.*?)\*\*', r'\1', line)
    line = re.sub(r'\*(.*?)\*', r'\1', line)
    line = re.sub(r'`(.*?)`', r'\1', line)
    line = line.replace('---', ' - ')
    line = line.replace('Ł', 'L').replace('ł', 'l').replace('—', ' - ').replace('–', '-')
    line = line.replace('κ', 'kappa').replace('≤', '<=').replace('≥', '>=')
    line = line.replace('\u201c', '"').replace('\u201d', '"').replace('\u2018', "'").replace('\u2019', "'")
    return line.strip()


def render_table(pdf, lines):
    rows = []
    for line in lines:
        if re.match(r'^[\|\s\-:]+$', line):
            continue
        cells = [c.strip() for c in line.strip('|').split('|')]
        rows.append(cells)
    if not rows:
        return

    n_cols = max(len(r) for r in rows)
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    col_w = usable_w / n_cols
    total_table_h = len(rows) * 5.5 + 8

    if pdf.get_y() + total_table_h > 265:
        pdf.add_page()

    pdf.ln(1)
    for i, row in enumerate(rows):
        pdf.set_x(pdf.l_margin)
        is_header = (i == 0)
        for j in range(n_cols):
            cell = row[j] if j < len(row) else ''
            text = clean(cell)
            if is_header:
                pdf.set_font('Helvetica', 'B', 7)
                pdf.set_fill_color(230, 238, 248)
                pdf.cell(col_w, 5.5, text[:34], border=1, fill=True)
            else:
                pdf.set_font('Helvetica', '', 7.5)
                pdf.set_fill_color(255, 255, 255)
                pdf.cell(col_w, 5.0, text[:34], border=1, fill=False)
        pdf.ln()
    pdf.ln(3)


def main():
    with open(PAPER_PATH, encoding='utf-8') as f:
        raw = f.read()

    pdf = PaperPDF(orientation='P', unit='mm', format='A4')
    pdf.set_margins(20, 22, 20)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    lines = raw.split('\n')
    in_code = False

    i = 0
    while i < len(lines):
        line = lines[i]

        if line.strip().startswith('```'):
            in_code = not in_code
            i += 1
            continue

        if in_code:
            pdf.set_x(pdf.l_margin)
            pdf.set_font('Courier', '', 7.5)
            pdf.set_fill_color(242, 242, 242)
            safe = line.replace('\r', '')
            if len(safe) > 100:
                safe = safe[:97] + '...'
            pdf.cell(0, 5, safe, ln=True, fill=True)
            i += 1
            continue

        # Display equation block: $$...$$
        eq_match = re.match(r'^\$\$(.+)\$\$$', line.strip())
        if eq_match:
            eq_png = render_equation_png(eq_match.group(1))
            if pdf.get_y() + 20 > 265:
                pdf.add_page()
            pdf.ln(1.5)
            from PIL import Image
            with Image.open(eq_png) as im:
                px_w, px_h = im.size
            # Render at crisp ~300 DPI scale: mm = px / 300 * 25.4
            eq_w_mm = min(px_w / 300.0 * 25.4 * 0.72, pdf.w - pdf.l_margin - pdf.r_margin)
            usable_w = pdf.w - pdf.l_margin - pdf.r_margin
            x_center = pdf.l_margin + (usable_w - eq_w_mm) / 2
            pdf.image(eq_png, x=x_center, w=eq_w_mm)
            pdf.ln(2.5)
            i += 1
            continue

        # Image embed: ![Caption](path)
        img_match = re.match(r'^!\[(.*?)\]\((.*?)\)', line.strip())
        if img_match:
            caption = img_match.group(1)
            rel_path = img_match.group(2)
            full_img_path = os.path.join(BASE_DIR, rel_path)
            if os.path.exists(full_img_path):
                if pdf.get_y() + 82 > 265:
                    pdf.add_page()
                pdf.ln(2)
                usable_w = pdf.w - pdf.l_margin - pdf.r_margin
                img_w = min(145, usable_w)
                x_center = pdf.l_margin + (usable_w - img_w) / 2
                pdf.image(full_img_path, x=x_center, w=img_w)
                pdf.ln(1)
                pdf.set_font('Helvetica', 'I', 8)
                pdf.set_text_color(90, 90, 90)
                pdf.cell(0, 5, caption, align='C')
                pdf.set_text_color(0, 0, 0)
                pdf.ln(3)
            i += 1
            continue

        # Tables
        if '|' in line and line.strip().startswith('|'):
            table_buf = [line]
            i += 1
            while i < len(lines) and '|' in lines[i] and lines[i].strip().startswith('|'):
                table_buf.append(lines[i])
                i += 1
            render_table(pdf, table_buf)
            continue

        # Headings
        if line.startswith('# ') and not line.startswith('## '):
            pdf.set_x(pdf.l_margin)
            pdf.set_font('Helvetica', 'B', 15)
            pdf.set_text_color(18, 42, 78)
            pdf.multi_cell(0, 7.5, clean(line[2:]))
            pdf.set_text_color(0, 0, 0)
            pdf.ln(2)
        elif line.startswith('## '):
            if pdf.get_y() > 240:
                pdf.add_page()
            pdf.set_x(pdf.l_margin)
            pdf.set_font('Helvetica', 'B', 11.5)
            pdf.set_text_color(25, 55, 110)
            pdf.multi_cell(0, 6.5, clean(line[3:]))
            pdf.set_text_color(0, 0, 0)
            pdf.ln(1)
        elif line.startswith('### '):
            if pdf.get_y() > 248:
                pdf.add_page()
            pdf.set_x(pdf.l_margin)
            pdf.set_font('Helvetica', 'B', 9.5)
            pdf.set_text_color(45, 75, 130)
            pdf.multi_cell(0, 5.5, clean(line[4:]))
            pdf.set_text_color(0, 0, 0)
        elif line.startswith('#### '):
            pdf.set_x(pdf.l_margin)
            pdf.set_font('Helvetica', 'BI', 8.5)
            pdf.multi_cell(0, 5.5, clean(line[5:]))
        elif re.match(r'^-{3,}$', line.strip()):
            pdf.set_x(pdf.l_margin)
            pdf.set_draw_color(200, 200, 200)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(2.5)
        elif line.strip().startswith('- ') or line.strip().startswith('* '):
            pdf.set_x(pdf.l_margin + 4)
            pdf.set_font('Helvetica', '', 9)
            pdf.multi_cell(0, 5, '- ' + clean(line.strip()[2:]))
        elif re.match(r'^\d+\. ', line.strip()):
            pdf.set_x(pdf.l_margin + 4)
            pdf.set_font('Helvetica', '', 9)
            pdf.multi_cell(0, 5, clean(line.strip()))
        elif line.strip().startswith('> '):
            pdf.set_x(pdf.l_margin + 5)
            pdf.set_font('Helvetica', 'I', 8.5)
            pdf.set_text_color(80, 80, 80)
            pdf.multi_cell(pdf.w - pdf.l_margin - pdf.r_margin - 5, 5, clean(line.strip()[2:]))
            pdf.set_text_color(0, 0, 0)
        elif line.strip() == '':
            pdf.ln(1.8)
        else:
            pdf.set_x(pdf.l_margin)
            pdf.set_font('Helvetica', '', 9)
            pdf.multi_cell(0, 5, clean(line))

        i += 1

    pdf.output(OUT_PATH)
    size = os.path.getsize(OUT_PATH)
    print(f'PDF regenerated cleanly: {OUT_PATH}')
    print(f'File size: {size:,} bytes ({size/1024:.1f} KB)')


if __name__ == '__main__':
    main()
