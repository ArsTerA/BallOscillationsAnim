import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp

# ==================== 1. ФИЗИЧЕСКАЯ МОДЕЛЬ ====================
def get_trajectory(m, c1, c2, d, t_max, dt):
    """
    Решает уравнение движения и возвращает массивы времени, координат и скоростей.
    """
    def equations(t, y):
        x, v = y
        # Сила левой пружины (работает, если шарик сжимает её, т.е. x < 0)
        F_left = -c1 * x if x < 0 else 0.0
        # Сила правой пружины (работает, если шарик сжимает её, т.е. x > 0)
        F_right = -c2 * x if x > 0 else 0.0
        
        acceleration = (F_left + F_right) / m
        return [v, acceleration]

    y0 = [-d, 0.0]  # Начальное положение и скорость
    t_eval = np.arange(0, t_max, dt)
    sol = solve_ivp(equations, (0, t_max), y0, t_eval=t_eval, method='RK45')
    return sol.t, sol.y[0]

# ==================== 2. ПАРАМЕТРЫ ЗАДАЧИ ====================
m = 1.0          # Масса шарика
c1 = 50.0        # Жесткость левой пружины
c2 = 100.0       # Жесткость правой пружины (разная, чтобы было интереснее)
r = 0.2          # Радиус шарика
l1 = 1.0         # Длина ненапряженной левой пружины
l2 = 1.0         # Длина ненапряженной правой пружины
d = 0.6          # Начальное отклонение влево

# Расстояние между стенками (из условия задачи)
L = l1 + l2 + 2 * r

# Время моделирования
t_max = 10.0
dt = 0.01

# Получаем траекторию движения
t_arr, x_arr = get_trajectory(m, c1, c2, d, t_max, dt)

# ==================== 3. НАСТРОЙКА ГРАФИКИ ====================
fig, ax = plt.subplots(figsize=(10, 4))
ax.set_xlim(0, L)
ax.set_ylim(-1.5 * r, 1.5 * r)
ax.set_aspect('equal')
ax.axis('off')  # Убираем оси для красоты
ax.set_title("Колебания шарика между двумя пружинами")

# Рисуем стенки
ax.plot([0, 0], [-0.5, 0.5], color='black', lw=4)
ax.plot([L, L], [-0.5, 0.5], color='black', lw=4)

# Создаем объекты, которые будем анимировать
# Шарик
ball = plt.Circle((0, 0), r, color='blue', zorder=5)
ax.add_patch(ball)

# Пружины (изначально пустые линии)
spring_left_line, = ax.plot([], [], color='red', lw=2)
spring_right_line, = ax.plot([], [], color='green', lw=2)

# Функция для рисования зигзага пружины
def draw_spring(x_start, x_end, y_center, n_coils=10, amplitude=0.1):
    """Возвращает координаты X и Y для рисования пружины-зигзага."""
    if abs(x_end - x_start) < 1e-5:
        return [x_start, x_end], [y_center, y_center]
    
    x = np.linspace(x_start, x_end, n_coils * 2 + 2)
    y = np.zeros_like(x)
    y[1:-1] = amplitude * np.array([(-1)**i for i in range(len(y)-2)])
    y += y_center
    return x, y

# ==================== 4. ФУНКЦИЯ АНИМАЦИИ ====================
def animate(frame):
    # Текущее положение шарика
    x = x_arr[frame]
    
    # Центр шарика по оси X (равновесие находится в точке L/2)
    center_x = L / 2 + x
    ball.set_center((center_x, 0))
    
    # --- Левая пружина ---
    # Она крепится к левой стенке (x=0) и идет до левого края шарика
    left_ball_edge = center_x - r
    # Если шарик ушел правее, чем длина пружины, пружина не растягивается (если она не прикреплена)
    # Но по условию "расстояние L = l1 + l2 + 2r" — в равновесии они касаются.
    # Если шарик движется вправо, левая пружина остается длины l1 (в покое).
    left_spring_end = min(left_ball_edge, l1) if x > 0 else left_ball_edge
    
    # Если пружина не прикреплена к шарику, и он ушел далеко вправо, она остается длины l1
    if left_ball_edge > l1:
        left_spring_end = l1
        
    sx, sy = draw_spring(0, left_spring_end, 0, n_coils=15)
    spring_left_line.set_data(sx, sy)

    # --- Правая пружина ---
    # Она крепится к правой стенке (x=L) и идет до правого края шарика
    right_ball_edge = center_x + r
    # Начало пружины (со стороны шарика)
    right_spring_start = max(right_ball_edge, L - l2)
    
    # Если шарик ушел влево, правая пружина остается длины l2
    if right_ball_edge < L - l2:
        right_spring_start = L - l2

    sx, sy = draw_spring(right_spring_start, L, 0, n_coils=15)
    spring_right_line.set_data(sx, sy)
    
    return ball, spring_left_line, spring_right_line

# ==================== 5. ЗАПУСК ====================
# Interval - задержка между кадрами в мс. 
# Чтобы анимация шла в реальном времени, interval = dt * 1000
ani = animation.FuncAnimation(fig, animate, frames=len(t_arr), interval=dt*1000, blit=True)

plt.show()