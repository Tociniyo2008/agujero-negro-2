import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import matplotlib.pyplot as plt
import time

# --- CLASE SONDA: Registra telemetría ---
class Sonda:
    def __init__(self, pos, vel):
        self.pos = np.array(pos, dtype=np.float64)
        self.vel = np.array(vel, dtype=np.float64)
        self.historial_r = []
        self.historial_t = []
        self.activa = True
        self.tiempo_inicio = time.time()

    def actualizar(self, G, M, c, dt):
        if not self.activa: return
        
        r_vec = self.pos
        r = np.linalg.norm(r_vec)
        
        # Física Relativista (Métrica de Schwarzschild)
        if r < (2 * G * M) / (c**2): # Cruce del horizonte
            self.activa = False
            return
            
        accel_mag = -(G * M) / (r**3)
        # Término de corrección de Einstein (lo que hace que sea como Interstellar)
        correccion = 1.0 + (3 * (G * M)**2) / (r**2 * c**2)
        accel = accel_mag * r_vec * correccion
        
        self.vel += accel * dt
        self.pos += self.vel * dt
        
        # Guardar datos para la gráfica
        self.historial_r.append(r)
        self.historial_t.append(time.time() - self.tiempo_inicio)

# --- CLASE MOTOR PRINCIPAL ---
class MotorInterstellar:
    def __init__(self, n_particulas=8000):
        self.n = n_particulas
        self.G = 1.0
        self.M = 20.0
        self.c = 12.0
        self.rs = (2 * self.G * self.M) / (self.c**2)
        
        # Partículas del disco
        self.pos = np.zeros((self.n, 3), dtype=np.float32)
        self.vel = np.zeros((self.n, 3), dtype=np.float32)
        self.col = np.random.uniform(0.6, 1.0, (self.n, 3)).astype(np.float32)
        
        # Estrellas de fondo
        self.estrellas = np.random.uniform(-150, 150, (3000, 3))
        
        # Sondas
        self.sondas = []
        self.generar_disco()

    def generar_disco(self):
        radios = np.random.uniform(self.rs * 3, 30, self.n)
        angulos = np.random.uniform(0, 2 * np.pi, self.n)
        self.pos[:, 0] = radios * np.cos(angulos)
        self.pos[:, 1] = np.random.normal(0, 0.3, self.n)
        self.pos[:, 2] = radios * np.sin(angulos)
        v_mag = np.sqrt(self.G * self.M / radios)
        self.vel[:, 0] = -v_mag * np.sin(angulos)
        self.vel[:, 2] = v_mag * np.cos(angulos)

    def lanzar_sonda(self):
        # Lanza una sonda desde el borde del sistema
        print("¡Sonda lanzada! Recopilando telemetría...")
        nueva_sonda = Sonda([25.0, 0.0, 0.0], [0.0, 0.0, 1.5])
        self.sondas.append(nueva_sonda)

    def mostrar_grafica(self, sonda):
        plt.figure("Telemetría de la Sonda", figsize=(8, 5))
        plt.plot(sonda.historial_t, sonda.historial_r, color='cyan', label='Radio de la sonda')
        plt.axhline(y=self.rs, color='red', linestyle='--', label='Horizonte de Eventos (Rs)')
        plt.title("Caída en el Agujero Negro (Métrica de Schwarzschild)")
        plt.xlabel("Tiempo transcurrido (s)")
        plt.ylabel("Distancia al Centro (Unidades)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()

    def actualizar(self, dt=0.016):
        # Actualizar partículas del disco
        r_vec = self.pos
        dist = np.linalg.norm(r_vec, axis=1, keepdims=True)
        accel = -self.G * self.M * r_vec / (dist**3) * (1 + 3/(dist**2))
        self.vel += accel * dt
        self.pos += self.vel * dt
        
        # Actualizar sondas y detectar si caen
        for s in self.sondas[:]:
            s.actualizar(self.G, self.M, self.c, dt)
            if not s.activa:
                self.mostrar_grafica(s)
                self.sondas.remove(s)

    def dibujar(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        
        # 1. Dibujar Estrellas
        glPointSize(1)
        glBegin(GL_POINTS)
        glColor3f(0.8, 0.8, 1.0)
        for p in self.estrellas: glVertex3f(*p)
        glEnd()

        # 2. Dibujar Agujero Negro (Esfera real)
        quad = gluNewQuadric()
        glColor3f(0, 0, 0)
        gluSphere(quad, self.rs, 40, 40)
        
        # Horizonte brillante
        glPointSize(20)
        glBegin(GL_POINTS)
        glColor4f(1.0, 0.4, 0.0, 0.2)
        glVertex3f(0, 0, 0)
        glEnd()

        # 3. Dibujar Disco de Acreción (Puntos masivos)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glVertexPointer(3, GL_FLOAT, 0, self.pos)
        glColorPointer(3, GL_FLOAT, 0, self.col)
        glDrawArrays(GL_POINTS, 0, self.n)
        
        # 4. Dibujar Sondas activas
        glPointSize(10)
        glBegin(GL_POINTS)
        glColor3f(0, 1, 0) # Sondas en verde
        for s in self.sondas: glVertex3f(*s.pos)
        glEnd()
        
        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_COLOR_ARRAY)

def ejecutar():
    pygame.init()
    res = (1280, 720)
    pygame.display.set_mode(res, DOUBLEBUF | OPENGL)
    pygame.display.set_caption("Simulador Gargantúa - Motor de Física")
    
    gluPerspective(45, (res[0]/res[1]), 0.1, 300.0)
    glTranslatef(0, -10, -60)
    glRotatef(35, 1, 0, 0)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    motor = MotorInterstellar()
    reloj = pygame.time.Clock()

    print("\n--- MENÚ ---")
    print("[S] Lanzar Sonda | [R] Reiniciar | [ESC] Salir")
    print("Flechas ARRIBA/ABAJO para cambiar masa")

    while True:
        for event in pygame.event.get():
            if event.type == QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
                pygame.quit()
                return
            if event.type == KEYDOWN:
                if event.key == K_s: motor.lanzar_sonda()
                if event.key == K_r: motor.generar_disco()
                if event.key == K_UP: motor.M += 2; motor.rs = (2 * motor.G * motor.M) / (motor.c**2)
                if event.key == K_DOWN: motor.M -= 2; motor.rs = (2 * motor.G * motor.M) / (motor.c**2)

        glRotatef(0.1, 0, 1, 0)
        motor.actualizar()
        motor.dibujar()
        pygame.display.flip()
        reloj.tick(60)

if __name__ == "__main__":
    ejecutar()