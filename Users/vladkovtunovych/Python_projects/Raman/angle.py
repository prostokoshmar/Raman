import pyautogui as pag
import time
import os
import datetime 
import threading
try:
    from pynput import keyboard
except Exception:
    keyboard = None
    print("pynput not installed: to enable the break key, install it with: pip install pynput")

_stop_event = threading.Event()

def _on_press(key):
    """Global key press handler: set stop event when ESC or 'q' is pressed."""
    try:
        if keyboard is None:
            return
        if key == keyboard.Key.esc:
            print("Stop key pressed: ESC")
            _stop_event.set()
            return False  # stop listener
        # handle regular character key like 'q'
        if hasattr(key, 'char') and key.char == 'q':
            print("Stop key pressed: q")
            _stop_event.set()
            return False
    except Exception:
        pass

def restart():
    pag.click(551, 376) # Click on browser menu
    pag.click(1153, 294) # Click on "manage website" menu
    pag.write('angle.wtf')
    time.sleep(3)
    pag.click(1249, 260) # Click on "angle.wtf" menu
    pag.click(993, 529) # Click on "remove" button
    time.sleep(1.5)
    pag.click(1500, 525) # Click on "confirm" button
    pag.click(617, 69) # Click on "restart" button
    time.sleep(1)

    
    
def write_angle(a):
    pag.click(357, 458)
    pag.write(str(a))
    pag.press('enter')
    time.sleep(0.5)
def main():
    # start global keyboard listener (if available) to allow breaking with ESC or 'q'
    listener = None
    if keyboard is not None:
        listener = keyboard.Listener(on_press=_on_press)
        listener.start()

    for a in range(0, 361):
        if _stop_event.is_set():
            print("Stop event set, exiting loop.")
            break
        if a == 214:
            continue
        
        write_angle(a)
        a += 1
        if a % 4 == 0:
            time.sleep(2)  # wait a bit before taking screenshot
            pag.click(550, 375)
            time.sleep(3)
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            screenshot = pag.screenshot(f"screenshot_{timestamp}.png", region=(280, 510, 250, 150))
            screenshot.save(f"screenshot_{timestamp}.png") 
            restart()
        time.sleep(0.5)

    # ensure listener is stopped cleanly
    if listener is not None:
        try:
            listener.stop()
        except Exception:
            pass
    
    
    
if __name__ == "__main__":
    main()