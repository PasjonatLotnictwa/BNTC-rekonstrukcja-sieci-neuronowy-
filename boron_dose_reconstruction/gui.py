"""CERBER: simple window for boron-dose reconstruction (simulation only, not clinical software).

    python gui.py

1. choose a head and a tumour, 2. simulate a scan and reconstruct the dose, 3. compare the maps, save them to CSV.
"""
import csv
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
from cases import BACK_SD, SCALE_SD, TILT_SD, Body
from physics import XC, XF
from reconstruct import Patient, reconstruct

NEUTRONS = {'10⁸': 1e8, '10⁹ (skan ok. 0,5 s)': 1e9, '10¹⁰ (ok. 5 s)': 1e10, '10¹² (ok. 9 min)': 1e12}
VIEWS = {'Z boku (y, z)': (1, 2, 0), 'Z przodu (x, z)': (0, 2, 1), 'Z góry (x, y)': (0, 1, 2)}   # horizontal, vertical, slice axis


def simulate_and_reconstruct(head, at, radius, ratio, neutrons, rng):
    """One simulated scan of one head. at = tumour centre [cm] or None. Doses in mGy per 1e12 source neutrons."""
    case = head.case(np.random.default_rng(1), foci=0 if at is None else 1, at=at, radius=radius, ratio=ratio, level=10)
    scale, back, tilt = rng.normal(size=3)                                # errors the reconstruction does not know about
    signal = np.exp(SCALE_SD * scale) * (case['sig'] + TILT_SD * tilt * case['sigz'])
    background = np.exp(BACK_SD * back) * case['bfac'] * head.b
    counts = rng.poisson(neutrons * (signal + background))
    r = reconstruct(Patient.of(head), counts, neutrons)
    true = (case['S'] + TILT_SD * tilt * case['Sz']) * head.gy * 1e3
    return dict(true=true, dose=r['dose'] * 1e3, sd=r['dose_sd'] * 1e3, prob=r['tumour_probability'], no_tumour=r['no_tumour'],
                tumour=case['tumour'], mass=head.mass, ok=head.ok, counts=int(counts.sum()))


class GUI:
    def __init__(self, root):
        self.root = root; self.rng = np.random.default_rng(); self.head_no = 1; self.head = None; self.at = None
        self.result = None; self.error = None; self.busy = False
        root.title('CERBER | Rekonstrukcja dawki borowej'); root.geometry('1180x640'); root.minsize(1080, 580)

        left = ttk.Frame(root, padding=14); left.pack(side='left', fill='y')
        self.head_text = tk.StringVar(); self.tumour = tk.BooleanVar(value=True)
        self.radius = tk.DoubleVar(value=2.); self.ratio = tk.DoubleVar(value=3.5); self.neutrons = tk.StringVar(value=list(NEUTRONS)[1])
        ttk.Label(left, textvariable=self.head_text).pack(anchor='w')
        self.buttons = [self.button(left, 'Nowa głowa', self.new_head), self.button(left, 'Losowe miejsce guza', self.new_tumour)]
        ttk.Checkbutton(left, text='Guz jest w głowie', variable=self.tumour).pack(anchor='w', pady=(10, 0))
        self.slider(left, 'Promień guza: {:.1f} cm', self.radius, .8, 4.5)
        self.slider(left, 'Bor w guzie / zdrowa tkanka: {:.1f}', self.ratio, 1, 6)
        ttk.Label(left, text='Neutrony na pozycję detektora').pack(anchor='w', pady=(10, 0))
        ttk.Combobox(left, textvariable=self.neutrons, values=list(NEUTRONS), state='readonly').pack(fill='x')
        self.buttons.append(self.button(left, 'REKONSTRUUJ', self.run, pady=(16, 3)))
        self.buttons.append(self.button(left, 'Zapisz wynik (CSV)', self.save))

        right = ttk.Frame(root, padding=(0, 14, 14, 14)); right.pack(side='left', fill='both', expand=True)
        bar = ttk.Frame(right); bar.pack(fill='x')
        self.view = tk.StringVar(value=list(VIEWS)[0]); self.slice = tk.IntVar(value=5); self.slice_text = tk.StringVar()
        for name in VIEWS: ttk.Radiobutton(bar, text=name, value=name, variable=self.view, command=self.show_tumour).pack(side='left', padx=(0, 10))
        ttk.Label(bar, textvariable=self.slice_text, width=18).pack(side='left', padx=(10, 0))
        ttk.Scale(bar, from_=0, to=9, command=self.move_slice, variable=self.slice).pack(side='left', fill='x', expand=True)
        self.canvas = tk.Canvas(right, bg='white', highlightthickness=0); self.canvas.pack(fill='both', expand=True, pady=10)
        self.canvas.bind('<Configure>', lambda _: self.draw())
        self.status = tk.StringVar(); ttk.Label(right, textvariable=self.status, wraplength=700, justify='left').pack(fill='x')
        self.head_text.set('Głowa nr 1'); self.run()

    # --- widgets
    def button(self, parent, text, command, pady=3):
        b = ttk.Button(parent, text=text, command=command); b.pack(fill='x', pady=pady); return b

    def slider(self, parent, text, var, low, high):
        label = ttk.Label(parent, text=text.format(var.get())); label.pack(anchor='w', pady=(10, 0))
        ttk.Scale(parent, from_=low, to=high, variable=var, length=220, command=lambda v: label.config(text=text.format(float(v)))).pack(fill='x')

    # --- buttons
    def new_head(self):
        self.head_no += 1; self.head = None; self.at = None; self.head_text.set(f'Głowa nr {self.head_no}'); self.run()

    def new_tumour(self): self.at = None; self.tumour.set(True); self.run()

    def run(self):
        if self.busy: return
        self.busy = True; self.status.set('Liczę…'); self.error = None
        for b in self.buttons: b.config(state='disabled')
        settings = self.tumour.get(), self.radius.get(), self.ratio.get(), NEUTRONS[self.neutrons.get()]     # read here: tkinter belongs to the main thread
        self.thread = threading.Thread(target=self.compute, args=settings, daemon=True); self.thread.start(); self.root.after(100, self.wait)

    def compute(self, tumour, radius, ratio, neutrons):
        try:
            if self.head is None: self.head = Body('head', 90000 + self.head_no)
            if self.at is None: self.at = XF[self.rng.choice(np.flatnonzero(self.head.uptake > .9))]
            self.result = simulate_and_reconstruct(self.head, self.at if tumour else None, radius, ratio, neutrons, self.rng)
        except Exception as e: self.error = e

    def wait(self):
        if self.thread.is_alive(): self.root.after(100, self.wait); return
        self.busy = False
        for b in self.buttons: b.config(state='normal')
        if self.error is not None: self.status.set('Błąd obliczeń.'); messagebox.showerror('CERBER', str(self.error)); return
        r = self.result; text = f"Błąd mapy dawki: {100 * np.linalg.norm(r['dose'] - r['true']) / np.linalg.norm(r['true']):.0f} %"
        w = r['tumour'] * r['mass']
        if w.sum() > 0: text += f"   |   dawka w guzie: {r['dose'] @ w / w.sum():.2f} mGy, prawdziwa {r['true'] @ w / w.sum():.2f} mGy"
        self.status.set(text + f"   |   szansa, że guza nie ma: {100 * r['no_tumour']:.0f} %   |   zliczenia: {r['counts']}\n"
                        'Dawka w mGy na 10¹² neutronów źródła, sama składowa od boru. Tylko symulacja, nie do użytku klinicznego.')
        self.show_tumour()

    def save(self):
        if self.result is None: return
        path = filedialog.asksaveasfilename(defaultextension='.csv', initialfile='cerber_dawka.csv', filetypes=[('CSV', '*.csv')])
        if not path: return
        r = self.result
        try:
            with open(path, 'w', newline='') as f:
                w = csv.writer(f); w.writerow(['x_cm', 'y_cm', 'z_cm', 'true_mGy', 'reconstructed_mGy', 'sd_mGy', 'tumour_probability'])
                for i in np.flatnonzero(r['ok']): w.writerow([*XC[i], r['true'][i], r['dose'][i], r['sd'][i], r['prob'][i]])
            self.status.set('Zapisano: ' + path)
        except OSError as e: messagebox.showerror('CERBER', str(e))

    # --- maps
    def show_tumour(self):
        if self.at is not None: self.slice.set(int((self.at[VIEWS[self.view.get()][2]] + 10) // 2))
        self.draw()

    def move_slice(self, value): self.slice.set(round(float(value))); self.draw()

    def draw(self):
        c = self.canvas; c.delete('all'); h, v, s = VIEWS[self.view.get()]; k = self.slice.get()
        self.slice_text.set(f"Przekrój {'xyz'[s]} = {2 * k - 9} cm")
        if self.result is None: return
        r = self.result; top = max(r['true'].max(), r['dose'].max()); W, H = c.winfo_width(), c.winfo_height(); size = min((W - 90) / 30, (H - 100) / 10)
        maps = [('Prawdziwa dawka', r['true'], top, f'0 – {top:.1f} mGy'), ('Rekonstrukcja', r['dose'], top, f'0 – {top:.1f} mGy'), ('Szansa, że tu jest guz', r['prob'], 1, '0 – 100 %')]
        for m, (title, values, high, scale) in enumerate(maps):
            x0 = 25 + m * (10 * size + 25); y0 = 34
            cube = lambda a: np.moveaxis(np.reshape(a, (10, 10, 10)), s, 0)[k]      # rows: horizontal axis, columns: vertical axis
            val, ok, tum = cube(values), cube(r['ok']), cube(r['tumour']) > .3
            c.create_text(x0 + 5 * size, 16, text=title, font=('Helvetica', 14, 'bold'), fill='#191919')
            for i, j in np.argwhere(ok):
                c.create_rectangle(x0 + i * size, y0 + (9 - j) * size, x0 + (i + 1) * size, y0 + (10 - j) * size, fill=self.colour(val[i, j] / high), outline='')
            for i, j in np.argwhere(tum & ok): c.create_rectangle(x0 + i * size + 1, y0 + (9 - j) * size + 1, x0 + (i + 1) * size - 1, y0 + (10 - j) * size - 1, outline='#e2601d', width=2)
            c.create_rectangle(x0, y0, x0 + 10 * size, y0 + 10 * size, outline='#c3cad2')
            c.create_text(x0 + 5 * size, y0 + 10 * size + 20, text=f"poziomo {'xyz'[h]}, pionowo {'xyz'[v]}\nskala {scale}", justify='center', font=('Helvetica', 10), fill='#5f6670')
        c.create_text(25, y0 + 10 * size + 50, anchor='w', text='Ciemniej = więcej. Pomarańczowe ramki: prawdziwy guz.', font=('Helvetica', 11), fill='#5f6670')

    @staticmethod
    def colour(t):
        t = float(np.clip(t, 0, 1)); stops = [(241, 246, 252), (37, 125, 224), (11, 47, 94)]; k = 0 if t < .5 else 1; u = 2 * t - k
        return '#%02x%02x%02x' % tuple(int(a + (b - a) * u) for a, b in zip(stops[k], stops[k + 1]))


if __name__ == '__main__':
    window = tk.Tk(); GUI(window); window.mainloop()
