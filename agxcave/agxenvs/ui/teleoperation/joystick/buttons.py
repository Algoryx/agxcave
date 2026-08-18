# Xbox naming convention
A = 0
B = 1
Y = 2
X = 3
LB = 4
RB = 5
LT = 6
RT = 7
BACK = 8  # Xbox 360
VIEW = 8  # Xbox Series X
START = 9  # Xbox 360
MENU = 9  # Xbox Series X
LS = 11
RS = 12

# Playstation naming convention
CROSS = 0
CIRCLE = 1
TRIANGLE = 2
SQUARE = 3
L1 = 4
R1 = 5
L2 = 6
R2 = 7
SHARE = 8  # Playstation 4
CREATE = 8  # Playstation 5
OPTIONS = 9
L3 = 11
R3 = 12

# Format: Xbox|Playstation
BUTTON_NAMES = {
    A: "A|Cross",
    B: "B|Circle",
    Y: "Y|Triangle",
    X: "X|Square",
    LB: "LB|L1",
    RB: "RB|R1",
    LT: "LT|L2",
    RT: "RT|R2",
    BACK: "Back/View|Share/Create",
    START: "Start/Menu|Options",
    LS: "LS|L3",
    RS: "RS|R3",
}

CLOSE_BUTTON = START
TERMINATE_EPISODE_BUTTON = BACK

RESERVED_BUTTONS = (CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON)
