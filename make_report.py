"""Генерує графіки, звіт .docx і таблицю внеску .xlsx: python make_report.py --group 1 --variant 1"""

import argparse
import os
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

from main import limits
from solvers import METHODS, LinearSystem, gauss

p = argparse.ArgumentParser()
p.add_argument("--group", type=int, default=1)
p.add_argument("--variant", type=int, default=1)
p.add_argument("--name", default="________")
p.add_argument("--course", default="4 курс")
p.add_argument("--specialty", default="Інженерія програмного забезпечення")
p.add_argument("--github", default="")
a = p.parse_args()
os.makedirs("img", exist_ok=True)


def save(name):
    path = f"img/{name}.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    return path


def flow(name, nodes, jumps=()):
    """nodes: (тип, текст), тип o=овал, r=дія, d=умова; jumps: (звідки, куди, підпис, бік)."""
    n = len(nodes)
    _, ax = plt.subplots(figsize=(6, n * 0.85))
    ax.axis("off")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-n + 0.4, 0.6)
    for k, (t, text) in enumerate(nodes):
        y = -k
        if t == "d":
            ax.add_patch(
                Polygon([(-2.8, y), (0, y + 0.38), (2.8, y), (0, y - 0.38)], fill=False)
            )
        else:
            ax.add_patch(
                FancyBboxPatch(
                    (-2.5, y - 0.28),
                    5,
                    0.56,
                    fill=False,
                    boxstyle="round,pad=0,rounding_size=%s"
                    % (0.28 if t == "o" else 0.01),
                )
            )
        ax.text(0, y, text, ha="center", va="center", fontsize=8)
        if k < n - 1:
            ax.annotate(
                "",
                (0, y - 0.64 if nodes[k + 1][0] != "d" else y - 0.62),
                (0, y - 0.3 if t != "d" else y - 0.38),
                arrowprops={"arrowstyle": "->"},
            )
    for f, t, label, x in jumps:
        sx = np.sign(x) * (2.8 if nodes[f][0] == "d" else 2.5)
        ax.plot([sx, x, x], [-f, -f, -t], "k", lw=0.8)
        ax.annotate(
            "",
            (
                np.sign(x) * 2.5 if nodes[t][0] != "d" else np.sign(x) * 1.4,
                -t + (0 if nodes[t][0] != "d" else 0.19),
            ),
            (x, -t + (0 if nodes[t][0] != "d" else 0.19)),
            arrowprops={"arrowstyle": "->"},
        )
        ax.text(
            x,
            -(f + t) / 2,
            label,
            fontsize=8,
            ha="center",
            bbox={"fc": "white", "ec": "none"},
        )
    return save(name)


flows = [
    (
        "Метод Гаусса з вибором головного елемента",
        flow(
            "f_gauss",
            [
                ("o", "Початок"),
                ("r", "Ввести A, b, n"),
                ("r", "k = 1"),
                ("r", "p: max |a[i,k]|, i = k..n"),
                ("d", "|a[p,k]| ≈ 0 ?"),
                ("r", "Переставити рядки k і p"),
                ("r", "Обнулити a[i,k], i = k+1..n"),
                ("d", "k = n ?"),
                ("r", "Зворотний хід: x[n]..x[1]"),
                ("o", "Вивести x / кінець"),
            ],
            [(4, 9, "так: вироджена", 4.2), (7, 3, "ні: k = k+1", -4.2)],
        ),
    ),
]
for name, fname, step in [
    ("Метод Якобі", "f_jacobi", "x_new за формулою з x_old"),
    ("Метод Зейделя", "f_seidel", "x[i] з уже оновленими x[1..i-1]"),
]:
    flows.append(
        (
            name,
            flow(
                fname,
                [
                    ("o", "Початок"),
                    ("r", "Ввести A, b, ε, Kmax"),
                    ("r", "x = 0, k = 0"),
                    ("r", "x_old = x, k = k+1"),
                    ("r", step),
                    ("d", "max|x − x_old| < ε ?"),
                    ("d", "k ≥ Kmax або розбіжність ?"),
                    ("o", "Вивести x, k, статус / кінець"),
                ],
                [(5, 7, "так", 4.3), (6, 3, "ні", -4.2)],
            ),
        )
    )
flows.append(
    (
        "Перевірка діагональної переваги",
        flow(
            "f_dom",
            [
                ("o", "Початок"),
                ("r", "i = 1"),
                ("r", "S = Σ |a[i,j]|, j ≠ i"),
                ("d", "|a[i,i]| > S ?"),
                ("d", "i = n ?"),
                ("r", "Повернути True"),
                ("o", "Кінець"),
            ],
            [(3, 6, "ні: False", 4.3), (4, 2, "ні: i = i+1", -4.2)],
        ),
    )
)

# UML класів
fig, ax = plt.subplots(figsize=(9, 5))
ax.axis("off")
ax.set_xlim(0, 12)
ax.set_ylim(0, 8)


def box(x, y, title, body):
    h = 0.45 * (body.count("\n") + 2)
    ax.add_patch(Rectangle((x, y - h), 3.7, h, fill=False))
    ax.plot([x, x + 3.7], [y - 0.55] * 2, "k", lw=0.8)
    ax.text(
        x + 1.85, y - 0.28, title, ha="center", va="center", weight="bold", fontsize=9
    )
    ax.text(x + 0.1, y - 0.7, body, va="top", fontsize=8)


box(0.2, 7.8, "App", "- n, method, anim\n+ solution()\n+ convergence()\n+ animate()")
box(
    4.2,
    7.8,
    "LinearSystem",
    "+ A, b, exact\n+ from_variant()\n+ from_file()\n+ is_dominant()\n+ residual(x)",
)
box(8.2, 7.8, "Result", "+ x, iterations\n+ converged\n+ residuals\n+ history")
box(4.2, 3.6, "«module» solvers", "+ gauss(system)\n+ jacobi(system)\n+ seidel(system)")
for s, e, t in [
    ((3.9, 6.8), (4.2, 6.8), ""),
    ((2, 5.1), (4.2, 2.8), "викликає"),
    ((6, 3.6), (6, 4.6), "читає"),
    ((7.9, 2.8), (10, 5.1), "створює"),
]:
    ax.annotate("", e, s, arrowprops={"arrowstyle": "->", "ls": "--"})
    ax.text((s[0] + e[0]) / 2, (s[1] + e[1]) / 2, t, fontsize=8)
uml_c = save("uml_class")
# UML послідовності
fig, ax = plt.subplots(figsize=(9, 5))
ax.axis("off")
ax.set_xlim(-1, 10)
ax.set_ylim(0, 9)
for x, t in zip((0, 3, 6, 9), ("Користувач", "App", "LinearSystem", "solvers")):
    ax.text(x, 8.6, t, ha="center", bbox={"fc": "white"})
    ax.plot([x, x], [0.3, 8.3], "k--", lw=0.6)
for y, (s, e, t) in enumerate(
    [
        (0, 3, "вибір n, методу"),
        (3, 6, "from_variant(n)"),
        (6, 3, "система"),
        (3, 9, "метод(система)"),
        (9, 6, "residual(x)"),
        (6, 9, "норма"),
        (9, 3, "Result"),
        (3, 0, "графік / анімація"),
    ]
):
    ax.annotate("", (e, 7.6 - y), (s, 7.6 - y), arrowprops={"arrowstyle": "->"})
    ax.text((s + e) / 2, 7.7 - y, t, ha="center", fontsize=8)
uml_s = save("uml_seq")


# Експерименти
def timed(f, s):
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        r = f(s)
        ts.append(time.perf_counter() - t)
    return r, float(np.median(ts)) * 1000


rows, conv, sols = [], [], []
for d in (1.0, 0.1):
    for n in (5, 10, 20):
        s = LinearSystem.from_variant(a.group, a.variant, n, d)
        got = {}
        for m, f in METHODS.items():
            if d != 1 and m == "Гаусс":
                continue
            r, t = timed(f, s)
            got[m] = r
            rows.append(
                [
                    d,
                    n,
                    m,
                    r.iterations if m != "Гаусс" else "—",
                    f"{s.residual(r.x):.2e}",
                    f"{np.linalg.norm(r.x - s.exact):.2e}",
                    f"{t:.3f}",
                    "так" if r.converged else "ні",
                ]
            )
        if d != 1:
            continue
        plt.figure(figsize=(7, 4))
        for m in ("Якобі", "Зейдель"):
            plt.semilogy(got[m].residuals, label=m)
        v = np.maximum(got["Якобі"].residuals + got["Зейдель"].residuals, 1e-17)
        plt.ylim(v.min() / 3, v.max() * 3)
        plt.xlabel("ітерація")
        plt.ylabel("||Ax−b||")
        plt.title(f"Збіжність, n={n}")
        plt.legend()
        plt.grid()
        conv.append(save(f"conv{n}"))
        plt.figure(figsize=(7, 4))
        i = np.arange(1, n + 1)
        plt.plot(i, s.exact, "ko-", ms=9, label="точний")
        for (m, r), st in zip(got.items(), ("rs", "g^", "bx")):
            plt.plot(i, r.x, st, label=m)
        plt.xlim(*limits(i))
        plt.ylim(*limits(s.exact, *[r.x for r in got.values()]))
        plt.xlabel("i")
        plt.ylabel("x_i")
        plt.title(f"Розв'язок, n={n}")
        plt.legend()
        plt.grid()
        sols.append(save(f"sol{n}"))

# Критичний аналіз: a11 = 0
s = LinearSystem.from_variant(a.group, a.variant, 5)
A = s.A.copy()
A[0, 0] = 0
bad = LinearSystem(A, A @ s.exact, s.exact)
try:
    gauss(bad, pivot=False)
    fail = "помилки немає"
except ZeroDivisionError as e:
    fail = str(e)
try:
    fixed = f"‖x − x*‖ = {np.linalg.norm(gauss(bad).x - bad.exact):.2e}"
except ZeroDivisionError as e:
    fixed = str(e)

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(12)
H = lambda t: doc.add_heading(t, 1)
P = doc.add_paragraph


def table(data):
    t = doc.add_table(rows=len(data), cols=len(data[0]))
    t.style = "Table Grid"
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            t.cell(i, j).text = str(v)
            for r in t.cell(i, j).paragraphs[0].runs:
                r.font.size = Pt(10)
                r.bold = i == 0


def pic(path, caption, w=5.8, h=None):
    doc.add_picture(path, height=Inches(h)) if h else doc.add_picture(
        path, width=Inches(w)
    )
    P(caption)


doc.add_heading("Лабораторна робота № 2", 0)
P("Прямі та ітераційні методи розв'язання СЛАР")
P(f"Виконав: {a.name}. {a.course}. Спеціальність: «{a.specialty}».")
P(f"Академічна група: не вказана. Навчальний варіант: група {a.group}, № {a.variant}.")
P(
    "Мета: розробити програму, яка розв'язує Ax = b методами Гаусса (з вибором головного елемента), Якобі та Зейделя, і порівняти точність, збіжність та швидкодію для n = 5, 10, 20."
)
H("1. Технічне завдання")
for t in [
    "Генерація матриці за варіантом, введення з клавіатури (--manual) або з файлу (--file): n рядків по n+1 чисел.",
    "Параметри: ε = 1e-8 (--eps), максимум 20000 ітерацій (--max-iter).",
    "Інтерфейс: перемикачі n (5/10/20) і методу; кнопки «Розв'язок», «Збіжність», «Анімація»; автомасштабування осей.",
    "Вироджена матриця: повідомлення про помилку. Немає діагональної переваги: попередження, контроль розбіжності.",
    "Обмеження: щільні дійсні квадратні матриці; numpy.linalg.solve лише для перевірки. Стек: Python, numpy, matplotlib.",
]:
    doc.add_paragraph(t, style="List Bullet")
H("2. Методологія")
P(
    "Обрано V-model: вимоги відомі наперед і не змінюються, а кожному етапу проєктування відповідає перевірка: ТЗ ↔ приймальне тестування (пункти завдання), архітектура ↔ інтеграційна перевірка інтерфейсу, алгоритми ↔ модульні тести. Spiral та Agile доцільніші за високих ризиків або мінливих вимог."
)
H("3. Проєктування логіки")
for name, path in flows:
    pic(path, "Блок-схема: " + name, h=6.0)
P("Таблиця ідентифікаторів")
table(
    [
        ["Ім'я", "Тип", "Призначення"],
        ["A, b", "масив", "матриця та права частина"],
        ["x, old", "масив", "поточне й попереднє наближення"],
        ["M", "масив", "розширена матриця"],
        ["p, k", "int", "рядок головного елемента, крок/ітерація"],
        ["eps, max_iter", "float, int", "точність, ліміт"],
        ["gauss, jacobi, seidel", "функції", "методи розв'язання"],
        ["is_dominant", "функція", "перевірка переваги"],
        ["residual", "функція", "норма нев'язки"],
        ["LinearSystem, Result, App", "класи", "система, результат, інтерфейс"],
    ]
)
H("4. Програмна реалізація")
P(
    "variants.py — варіанти; solvers.py — методи; main.py — інтерфейс і анімація; test_lab2.py — тести; make_report.py — експерименти."
)
P(
    "Версія програми: 1.1. Призначення: розв’язання щільних СЛАР прямим методом Гаусса з вибором головного елемента та ітераційними методами Якобі й Зейделя."
)
P(
    "Гаусс: прямий хід O(n³) з перестановкою рядків, потім зворотний хід. Якобі: x_i(k+1) = (b_i − Σ a_ij x_j(k)) / a_ii. Зейдель відрізняється тим, що одразу використовує вже обчислені x_j(k+1). Критерій зупинки: max|x(k+1) − x(k)| < ε, початкове наближення — нульове."
)
H("4.1. Інструкція користувача")
P(
    "Для запуску встановіть Python 3.13 або новіший, створіть віртуальне середовище й встановіть пакети з requirements.txt. Інтерфейс: python main.py --group 1 --variant 1. Користувач може вибрати n=5/10/20, метод і натиснути «Розв'язок», «Збіжність» або «Анімація». Для власних даних використайте python main.py --file example.txt або python main.py --manual. Файл має містити n рядків по n+1 чисел: коефіцієнти рядка й вільний член."
)
P(
    "Параметри точності й ліміту задаються через --eps та --max-iter. Помилки введення, відсутній файл, несумісні розміри та вироджені системи мають показуватися як повідомлення, а не завершувати роботу з traceback. Для власної системи розмір задається введеними даними й не перемикається елементом n."
)
H("5. Аналітичне тестування")
table([["d", "n", "Метод", "Ітер.", "‖Ax−b‖", "‖x−x*‖", "мс", "Збіг"]] + rows)
P("Час — медіана 5 запусків, залежить від комп'ютера.")
for n, c, so in zip((5, 10, 20), conv, sols):
    pic(c, f"Збіжність, n = {n}")
    pic(so, f"Розв'язки, n = {n}")
get = lambda d, n, m: next(r[3] for r in rows if r[0] == d and r[1] == n and r[2] == m)
P(
    "Вплив d. Ітерацій при d = 1 → d = 0,1: "
    + "; ".join(
        f"n={n}: Якобі {get(1.0, n, 'Якобі')} → {get(0.1, n, 'Якобі')}, Зейдель {get(1.0, n, 'Зейдель')} → {get(0.1, n, 'Зейдель')}"
        for n in (5, 10, 20)
    )
    + "."
)
P(
    "Зменшення d послаблює діагональну перевагу: оцінка норми матриці ітерацій max Σ|a_ij|/|a_ii| наближається до 1, тому гарантована швидкість збіжності падає. Це верхня оцінка: фактичну швидкість визначає спектральний радіус, і вона залежить від знаків та структури матриці. Збіжність зберігається, бо перевага залишається строгою."
)
H("6. UML-діаграми")
pic(uml_c, "Діаграма класів")
pic(uml_s, "Діаграма послідовності")
H("7. Тестування, документування, репозиторій")
P(
    "Початкова перевірка перед змінами: виконано 6 модульних тестів — три методи для варіанта 1 групи 1, нульовий головний елемент, вироджена матриця та розбіжність. Фактичний результат: усі 6 пройшли."
)
table(
    [
        [
            "Етап тестування",
            "Сценарій",
            "Фактичний результат",
            "Очікуваний результат",
            "Критичність",
        ],
        [
            "Початкове",
            "Гаусс, Якобі, Зейдель; n=5/10/20; група 1 №1",
            "6/6 тестів пройшли",
            "Розв'язки близькі до точних",
            "Висока",
        ],
        [
            "Початкове",
            "Нульовий pivot із/без перестановки",
            "Тест пройшов",
            "Pivoting розв'язує, без pivot — контрольована помилка",
            "Висока",
        ],
        [
            "Початкове",
            "Вироджена система та розбіжність",
            "Тести пройшли",
            "Виявляється помилка/статус незбіжності",
            "Висока",
        ],
        [
            "Регресійне",
            "Усі 82 варіанти, n=5/10/20, 3 методи й d=1.0 та 0.1 (1476 перевірок)",
            "Пройшло; похибка ≤ 1e-5",
            "Збіг і похибка до 1e-5",
            "Висока",
        ],
        [
            "Регресійне",
            "Ввід із файлу/клавіатури, некоректний рядок",
            "Пройшло",
            "Коректний парсинг або зрозуміле повідомлення",
            "Середня",
        ],
        [
            "Регресійне",
            "Графіки, перемикачі, кнопки та кадр анімації з backend Agg",
            "Пройшло",
            "Без винятку; кадр створено",
            "Середня",
        ],
    ]
)
P(
    "Початковий набір — це запуск до змін (6/6). Після доопрацювання: 12/12 тестів пройшли. Окремо перевірено 1476 комбінацій: 82 варіанти × 3 розміри × 3 методи × 2 значення d. UI та анімацію перевірено програмно на безекранному backend Agg, не кліками на фізичному дисплеї. GitHub: "
    + (a.github or "________ (вставити посилання після push)")
)
H("8. AI Interaction Log")
P(
    "Рівень залучення: високий. За словами автора, початкові код, тести й чернетку звіту створив Claude. У цьому доопрацюванні використано GitHub Copilot, модель GPT-6 Luna. Студент надав вихідні матеріали, вимоги, персональні дані й вказівки щодо варіанта та приватного репозиторію. Самостійний ручний внесок студента не заявляється, бо він не підтверджений у цій взаємодії."
)
P(
    "Запити до GitHub Copilot (GPT-6 Luna): 1) звірити вимоги, налаштувати залежності, перевірити тести, інтерфейс і введення, підготувати звіт і приватний GitHub push; 2) перевірити всі варіанти при d=0.1, спростити стиль, створити фінальні копії документів і детальну підготовку до захисту, додати коміти та push. Результати та зміни наведені в цьому журналі й репозиторії."
)
P(
    "У початковій чернетці звіту був наведений фрагмент першого prompt-а Claude: «Зроби мені цю роботу і вишли готові файли до здачі й поясни…». Повний текст prompt-а й вихідний чат у матеріалах відсутні, тому фрагмент не перевірений незалежно."
)
P(
    "Точні частки внеску не вказані: історія розробки Claude, деталізація власних правок студента й погоджений спосіб оцінювання не надані. Порожні відсотки не означають нульовий внесок; їх можна заповнити лише за власними доказами. Публічне посилання на цей чат і скриншоти в матеріалах не надані."
)
P("Скріншоти діалогу та публічне посилання на чат: не надані.")
P(
    "Критичний аналіз: Гаусс без вибору головного елемента (gauss(pivot=False)). У матриці варіанта (n = 5) покладено a11 = 0, b перераховано."
)
P(f"Без вибору: збій «{fail}». З вибором головного елемента: {fixed}.")
P("Виправлення: p = k + argmax|M[k:, k]|, потім M[[k, p]] = M[[p, k]].")
P(
    "Зміни під час цієї взаємодії: додано валідацію номера варіанта й параметрів, безпечну перевірку ручного введення, обробку помилок файлу та випадку відсутнього еталонного розв’язку; перемикач n вимикається для систем користувача. Додано тести всіх варіантів, джерел вводу, UI callbacks та анімації. Перевіркою виявлено, що первісно додана межа CLI рахувала кількість груп замість кількості варіантів; виправлено й повторно протестовано. Історичні помилки попередніх моделей не приписуються без окремих доказів."
)
H("Висновки")
P(
    "Реалізовано три методи. Гаусс дає розв'язок за скінченну кількість операцій; ітераційні методи дають точність, задану критерієм зупинки, і потребують умов збіжності. Порівняння кількості ітерацій, похибки та часу наведено в таблиці. Для малих щільних систем прямий метод є надійним вибором; ітераційні доцільні для великих розріджених систем з діагональною перевагою."
)
doc.save("Zvit_LR2.docx")

wb = Workbook()
ws = wb.active
ws.title = "Внесок"
ws.append(
    [
        "Етап",
        "Що зроблено",
        "Частка AI, %",
        "Частка студента, %",
        "Доказ (промт / коміт / скріншот)",
    ]
)
contribution_rows = [
    (
        "ТЗ",
        "Вимоги та обмеження",
        "Студент надав вимоги; формулювання ТЗ підготовлено AI. Доказ: запити цього чату.",
    ),
    (
        "Методологія",
        "V-model",
        "Опис у початковому звіті наданий із комплектом Claude; у цій сесії істотно не змінювався.",
    ),
    (
        "Проєктування",
        "Блок-схеми, ідентифікатори",
        "Схеми були в початковому комплекті; у цьому доопрацюванні не перемальовувались.",
    ),
    (
        "Реалізація",
        "Методи, інтерфейс, анімація",
        "Початковий код створений Claude; Copilot виправив валідацію, введення, помилки та еталонний розв’язок.",
    ),
    (
        "Тестування",
        "Тести, таблиця, графіки",
        "Claude надав базові тести; Copilot додав регресію, перевірки d=0.1, вводу й UI та запустив їх.",
    ),
    (
        "UML",
        "Класи, послідовність",
        "Діаграми надані з початковим комплектом; у цій сесії не змінювались.",
    ),
    (
        "Документування",
        "Звіт, README",
        "Copilot оновив інструкцію, журнал, генератор звіту й таблицю; студент надав ім’я, курс і спеціальність.",
    ),
]
for stage, description, evidence in contribution_rows:
    ws.append(
        [
            stage,
            description,
            None,
            None,
            evidence
            + " Числові частки не оцінювалися без підтверджених обсягів робіт.",
        ]
    )
ws.append(
    [
        "Разом (середнє)",
        "",
        '=IF(COUNT(C2:C8)=0,"",AVERAGE(C2:C8))',
        '=IF(COUNT(D2:D8)=0,"",AVERAGE(D2:D8))',
    ]
)
ws.append(
    [
        "Числові частки залишені порожніми: наданих даних недостатньо для чесної кількісної оцінки; доступні факти та підтвердження описані у стовпці E."
    ]
)
for c, w in zip("ABCDE", (18, 34, 14, 20, 36)):
    ws.column_dimensions[c].width = w
for row in ws.iter_rows():
    for c in row:
        c.font = Font(name="Arial", bold=c.row == 1)
        c.alignment = Alignment(wrap_text=True, vertical="top")
wb.save("Vnesok_AI.xlsx")
for r in rows:
    print(*r)
print(fail, fixed)
