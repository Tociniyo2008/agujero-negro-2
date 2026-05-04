import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *


class CuerpoAstral:
    def __init__(self, nombre, radio_orbita, radio_cuerpo, color,
                 masa=1.0, vel_angular=0.01, tipo="planeta"):
        self.nombre       = nombre
        self.radio_orbita = float(radio_orbita)
        self.radio_cuerpo = float(radio_cuerpo)
        self.color        = color
        self.masa         = masa
        self.vel_angular  = vel_angular
        self.angulo       = np.random.uniform(0, 2 * np.pi)
        self.tipo         = tipo
        self.activo       = True
        self.inclinacion  = np.random.uniform(-8, 8)   # grados respecto al plano
        self.rotacion     = 0.0
        self._q           = None                        # quadric reutilizable

    @property
    def pos(self):
        inc = np.radians(self.inclinacion)
        x   = self.radio_orbita * np.cos(self.angulo)
        z   = self.radio_orbita * np.sin(self.angulo)
        y   = x * np.sin(inc) * 0.3
        return np.array([x, y, z], dtype=float)

    # ------------------------------------------------------------------
    def actualizar(self, dt, rs):
        if self.radio_orbita <= rs * 1.3:
            self.activo = False
            return
        # Velocidad kepleriana (radio más pequeño → más rápido)
        omega = self.vel_angular / max(0.1, (self.radio_orbita / 60) ** 0.5)
        self.angulo += omega * dt * 60
        self.angulo %= (2 * np.pi)
        self.rotacion += 1.5 * dt
        # Espiral lenta hacia el agujero
        self.radio_orbita -= 0.004 * dt * 60

    # ------------------------------------------------------------------
    def dibujar(self):
        if self._q is None:
            self._q = gluNewQuadric()
        pos = self.pos

        # ── Anillo orbital (muy transparente) ──
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(0.6)
        glBegin(GL_LINE_LOOP)
        for a in np.linspace(0, 2 * np.pi, 120):
            glColor4f(*self.color, 0.12)
            inc = np.radians(self.inclinacion)
            x   = self.radio_orbita * np.cos(a)
            z   = self.radio_orbita * np.sin(a)
            y   = x * np.sin(inc) * 0.3
            glVertex3f(x, y, z)
        glEnd()
        glDisable(GL_BLEND)

        # ── Cuerpo ──
        glPushMatrix()
        glTranslatef(*pos)
        glRotatef(self.rotacion * 30, 0, 1, 0.3)

        if self.tipo == "estrella":
            # Núcleo brillante
            glColor3f(*self.color)
            gluSphere(self._q, self.radio_cuerpo, 28, 28)
            # Halos concéntricos
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            glColor4f(*self.color, 0.30)
            gluSphere(self._q, self.radio_cuerpo * 1.8, 16, 16)
            glColor4f(*self.color, 0.10)
            gluSphere(self._q, self.radio_cuerpo * 3.0, 16, 16)
            glDisable(GL_BLEND)

        else:  # planeta
            glColor3f(*self.color)
            gluSphere(self._q, self.radio_cuerpo, 28, 28)
            # Atmósfera tenue
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            cr, cg, cb = self.color
            glColor4f(cr * 0.6, cg * 0.6, cb, 0.12)
            gluSphere(self._q, self.radio_cuerpo * 1.25, 16, 16)
            glDisable(GL_BLEND)

        glPopMatrix()


# Alias de compatibilidad
class Planeta(CuerpoAstral):
    def __init__(self, nombre, radio_orbita, radio_cuerpo, color,
                 masa=1.0, vel_angular=0.01):
        super().__init__(nombre, radio_orbita, radio_cuerpo, color,
                         masa, vel_angular, "planeta")