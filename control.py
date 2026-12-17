
import pyautogui
import time
from common import *
from collections import deque
import math

pyautogui.FAILSAFE = True


class GestureController():
    def __init__(
        self, gestures, chargeups, cooldowns, should_locks, max_history=5):

        self.gestures = gestures
        self.chargeups = chargeups # how long do we need to hold gesture to activate it
        self.cooldowns = cooldowns # how long to wait until next gesture activates
        self.should_locks = should_locks # was the action run, but we still keeping gesure?

        self.action_map = {g: i for i, g in enumerate(self.gestures)}

        self.action = None  # what is last gesture?
        self.action_lock = False
        self.action_time = time.time() # how long since we started the gesture?
        self.last_fired_time = {} # at which moment was last action run?
        self.stats= None

        #self.action_start_pos = {}
        #self.action_start_dir = {}
        

        self.history = deque(maxlen=max_history) # this is for dynamic movements, max last frames

    def handle_gestures(self,prediction):

        if prediction not in self.action_map:
            return

        idx = self.action_map[prediction]
        current_time = time.time()

        if prediction == "idle":
            self.action = "idle"
            self.action_time = current_time
            self.action_lock = False
            return

        if prediction != self.action: # gesture changed
            self.action = prediction
            self.action_time = current_time
            self.action_lock = False
            return

        if self.action_lock: # make sure that lockable gestures are not fired repedeadly
            return

        # cooldown check
        last_fired = self.last_fired_time.get(prediction, 0)
        cooldown_limit = self.cooldowns[idx]
        if current_time - last_fired < cooldown_limit:
            return 

        # chargup logic
        elapsed = current_time - self.action_time
        chargeup_limit = self.chargeups[idx]

        if chargeup_limit > 0:
            progress = min(elapsed / chargeup_limit, 1.0)
            print(f"Chargeup [{prediction}]: {int(progress * 100)}%") # to remove later,
            # or make some kind of graphical circle loading thingie

            if elapsed >= chargeup_limit:
                self._execute_action( prediction,idx) 
        else:
            self._execute_action( prediction,idx) 


    #clean up tat mess - integrate with execute 
    def _handle_swipe(self, prediction, actions ={}):
        # MOTION LOGIC HERE!!!
        if not self.stats:
            return None

        speed = self.stats["speed"]
        delta_x, delta_y = self.stats["delta"]

        SWIPE_SPEED_MIN = 0.4 # move to the class as preset
        SWIPE_DISTANCE_MIN = 0.20 # move to the class as preset

        if speed > SWIPE_SPEED_MIN :
            print("detected swipe")
            if abs(delta_x) > abs(delta_y) and abs(delta_x) > SWIPE_DISTANCE_MIN:
                if delta_x > 0:
                    next_track()
                else:
                    prev_track()

        return None

    def _execute_action(self, prediction,idx):
        current_time = time.time()

        if prediction == "middle_finger":
            toggle_play_pause()
        elif prediction == "point":
            volume_up()
        elif prediction == "closed":
            volume_down()
        elif  prediction == "open":
            self._handle_swipe(prediction) # later include actions here, lambdas are good idea!
        # gesture - action bind

        
        # cooldown save
        self.last_fired_time[prediction] = current_time

        # action lock
        if self.should_locks[idx]:
            self.action_lock = True
        else:
            self.action_time = current_time # if not lockable this resets action to now

       


    def update(self, wrist_landmark):

        # logic for history keeping
        current_time = time.time()
        x, y = wrist_landmark.x, wrist_landmark.y

        self.history.append((current_time, x, y))

        if len(self.history) < 2:
            return None

        t_start, x_start, y_start = self.history[0]
        t_end, x_end, y_end = self.history[-1]

        # movement logic

        position = {"x": x_end, "y": y_end}
        delta_x = x_end - x_start
        delta_y = y_end - y_start

        distance = math.sqrt(delta_x**2 + delta_y**2)
        time_delta = t_end - t_start
        speed = distance / time_delta if time_delta > 0 else 0.0

        self.stats = {
            "position": position,
            "delta": (delta_x, delta_y),
            "speed": speed,
        }
        return self.stats


def volume_up():
    pyautogui.press("volumeup")

def volume_down():
    pyautogui.press("volumedown")

def toggle_play_pause():
    pyautogui.press("playpause")

def next_track():
    pyautogui.press("nexttrack")
def prev_track():
    pyautogui.press("prevtrack")

def custom_keypress(key_name):
    pyautogui.press(key_name)

def move_mouse_relative(dx, dy):
    pyautogui.move(dx, dy, duration=0.1)

def click_mouse():
    pyautogui.click()

