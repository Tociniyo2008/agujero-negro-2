
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
 
 
class Sonda:
    _contador = 0
 
    def __init__(self, pos, vel):
        Sonda._contador += 1
        self.id       = Sonda._contador
        self.pos      = np.array(pos, dtype=float)
        self.vel      = np.array(vel, dtype=float)
        self.activa   = True
        self.tiempo   = 0.0
        self._t_last  = 0.0          # último tiempo de registro
 
        # Historial comprimido (cada 0.08 s)
        self.hist_pos  = [list(self.pos)]
        self.hist_dist = [float(np.linalg.norm(self.pos))]
        self.hist_vel  = [float(np.linalg.norm(self.vel))]
        self.hist_t    = [0.0]
 
    # ------------------------------------------------------------------
    def actualizar_fisica(self, motor, dt):
        r = np.linalg.norm(self.pos)
        if r <= motor.rs * 1.05 or r > 600:
            self.activa = False
            return
 
        dir_r    = self.pos / r
        a_newton = -(motor.G * motor.M / r ** 2) * dir_r
        # Corrección relativista de Schwarzschild (primer orden)
        corr_rel = 1.0 + 1.5 * (motor.rs / r)
        a_total  = a_newton * corr_rel
 
        self.vel   += a_total * dt
        self.pos   += self.vel * dt
        self.tiempo += dt
 
        # Registrar a intervalos para no saturar RAM
        if (self.tiempo - self._t_last) >= 0.08:
            self._t_last = self.tiempo
            self.hist_pos.append(list(self.pos))
            self.hist_dist.append(float(np.linalg.norm(self.pos)))
            self.hist_vel.append(float(np.linalg.norm(self.vel)))
            self.hist_t.append(self.tiempo)
 
    # ------------------------------------------------------------------
    def generar_grafica(self, rs):
        if len(self.hist_t) < 3:
            return
 
        BG = '#080d18'
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=BG)
 
        for ax in axes:
            ax.set_facecolor('#0c1424')
            for sp in ax.spines.values():
                sp.set_color('#1a3a5c')
            ax.tick_params(colors='#6ab0d0', labelsize=8)
            ax.xaxis.label.set_color('#90c0d8')
            ax.yaxis.label.set_color('#90c0d8')
            ax.grid(True, color='#1a3a5c', linewidth=0.5, alpha=0.7)
 
        # — Distancia vs tiempo —
        ax1 = axes[0]
        ax1.plot(self.hist_t, self.hist_dist, color='#00e5c0', lw=1.5, label='Distancia')
        ax1.axhline(rs, color='#ff3333', ls='--', lw=1.0, label=f'Rs = {rs:.2f}')
        ax1.fill_between(self.hist_t, 0, rs, alpha=0.08, color='red')
        ax1.set_title(f'Sonda {self.id} — Distancia al Agujero Negro',
                      color='white', fontsize=10, pad=8)
        ax1.set_xlabel('Tiempo (s)')
        ax1.set_ylabel('Distancia')
        ax1.legend(facecolor='#0c1424', labelcolor='white',
                   edgecolor='#1a3a5c', fontsize=8)
 
        # — Velocidad vs tiempo —
        ax2 = axes[1]
        ax2.plot(self.hist_t, self.hist_vel, color='#ffaa22', lw=1.5)
        ax2.set_title(f'Sonda {self.id} — Velocidad',
                      color='white', fontsize=10, pad=8)
        ax2.set_xlabel('Tiempo (s)')
        ax2.set_ylabel('Velocidad')
 
        plt.tight_layout(pad=2.0)
        fname = f'telemetria_sonda_{self.id}.png'
        plt.savefig(fname, dpi=110, facecolor=BG, bbox_inches='tight')
        plt.close()
        print(f"[Telemetría] Guardada → {fname}")