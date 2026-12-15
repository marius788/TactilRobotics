"""MuJoCo und vier echte Taktilvideos im selben GLFW-Fenster."""
from contextlib import ExitStack
import time

import glfw
import mujoco
import numpy as np

if __package__:
    from .replay_video import TactileImages, tactile_panel
else:
    from replay_video import TactileImages, tactile_panel


class Playback:
    """Ein gemeinsamer Bildindex für Greifer, Objekte und alle vier Sensoren."""

    def __init__(self, episodes, fps, frame=0):
        self.episodes, self.fps = episodes, fps
        self.index = 0
        self.k = frame
        self.paused = False
        self.reset = True
        self.origin = None

    @property
    def episode(self):
        return self.episodes[self.index]

    def switch(self, step):
        self.index = (self.index + step) % len(self.episodes)
        self.k = 0
        self.origin = None
        self.reset = True

    def seek(self, k):
        self.k = min(max(k, 0), self.episode["length"] - 1)
        self.paused = True
        self.origin = None

    def advance(self, now):
        if self.paused:
            return
        if self.origin is None:
            self.origin = now - self.k / self.fps
        k = int((now-self.origin)*self.fps + 1e-6)
        if k >= self.episode["length"]:
            self.switch(1)
        else:
            self.k = k

    def key(self, window, key, scancode, action, mods):
        if action == glfw.RELEASE:
            return
        if key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            self.seek(self.k + (1 if key == glfw.KEY_RIGHT else -1))
        elif action == glfw.PRESS:
            if key in (glfw.KEY_P, glfw.KEY_SPACE):
                self.paused = not self.paused
                self.origin = None
            elif key in (glfw.KEY_N, glfw.KEY_B):
                self.switch(1 if key == glfw.KEY_N else -1)
            elif key == glfw.KEY_R:
                self.reset = True
            elif key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)


def layout(width, height):
    # Das Seitenverhältnis der Sensorbilder bleibt auch beim Skalieren erhalten.
    scale = min(width*.46/560, height/860)
    w, h = max(1, round(560*scale)), max(1, round(860*scale))
    return (mujoco.MjrRect(0, 0, width-w, height),
            mujoco.MjrRect(width-w, (height-h)//2, w, h))


def mouse_controls(window, model, camera, scene, playback):
    last = [0., 0.]

    def move(win, x, y):
        width, height = glfw.get_window_size(win)
        if not height:
            return
        dx, dy = (x-last[0])/height, (y-last[1])/height
        last[:] = x, y
        if x > layout(width, height)[0].width:
            return
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            mode = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            mode = mujoco.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        mujoco.mjv_moveCamera(model, mode, dx, dy, scene, camera)

    def click(win, button, action, mods):
        if button != glfw.MOUSE_BUTTON_LEFT or action != glfw.PRESS:
            return
        _, panel = layout(*glfw.get_window_size(win))
        x, y = glfw.get_cursor_pos(win)
        last[:] = x, y
        px = (x-panel.left)*560/panel.width
        py = (y-panel.bottom)*860/panel.height
        if 10 <= px <= 550 and abs(py-88) < 15:
            playback.seek(round((px-20)/520 * (playback.episode["length"]-1)))

    def zoom(win, dx, dy):
        mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -.06*dy, scene, camera)

    glfw.set_cursor_pos_callback(window, move)
    glfw.set_scroll_callback(window, zoom)
    glfw.set_mouse_button_callback(window, click)


def view(model, data, trajectories, episodes, z, root, info, set_camera, forward,
         capture=None, frame=0, task=None):
    if not glfw.init():
        raise RuntimeError("GLFW konnte kein Fenster erstellen.")
    with ExitStack() as stack:
        stack.callback(glfw.terminate)
        title = "Whiteboard" if (task == "board" or "board" in root.lower()) else "MagicCube"
        width, height = 1440, 860
        recording = capture and capture.suffix.lower() == ".mp4"
        if capture:
            capture.parent.mkdir(parents=True, exist_ok=True)
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        else:
            _, _, mw, mh = glfw.get_monitor_workarea(glfw.get_primary_monitor())
            width, height = min(width, int(.94*mw)), min(height, int(.90*mh))
        glfw.window_hint(glfw.SAMPLES, 2)
        window = glfw.create_window(width, height, f"XTac UMI G1  |  {title}  |  MuJoCo", None, None)
        if not window:
            raise RuntimeError("Kein OpenGL-Fenster verfügbar.")
        stack.callback(glfw.destroy_window, window)
        glfw.set_window_size_limits(window, 840, 540, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        stack.callback(context.free)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, context)
        scene = mujoco.MjvScene(model, maxgeom=1000)
        camera, option = mujoco.MjvCamera(), mujoco.MjvOption()
        option.sitegroup[3] = 0  # Markierung des TCP in den Originaldateien
        playback = Playback(episodes, info["fps"], frame)
        if recording:
            import av
            video = stack.enter_context(av.open(str(capture), "w"))
            stream = video.add_stream("libx264", rate=playback.fps)
            stream.width, stream.height = glfw.get_framebuffer_size(window)
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "17", "preset": "veryfast"}
        images = TactileImages(z, root, info)
        stack.callback(images.close)
        glfw.set_key_callback(window, playback.key)
        mouse_controls(window, model, camera, scene, playback)
        print("P Pause | N/B Episode | Pfeile Einzelbild | R Kamera | Esc Ende", flush=True)
        cached = None
        while not glfw.window_should_close(window):
            glfw.poll_events()
            w, h = glfw.get_framebuffer_size(window)
            if not w or not h:
                glfw.wait_events_timeout(.1)
                playback.origin = None
                continue
            if not capture:
                playback.advance(time.monotonic())
            ep, k = playback.episode, playback.k
            n = ep["episode_index"]
            poses, tcp, objects = trajectories[n]
            if playback.reset:
                set_camera(camera, tcp, objects)
                playback.reset = False
                print(f"Episode {n:02d}", flush=True)
            viewport, panel = layout(w, h)
            current = (n, k, w, h, playback.paused)
            if current != cached:
                raw = images.read(ep, k)
                forward(model, data, poses[k], k/playback.fps, objects, k)
                pixels = tactile_panel(raw, images.reference, ep, k, playback.fps,
                                       playback.paused, panel.width, panel.height)
                pixels = np.ascontiguousarray(pixels[::-1])
                cached = current
            mujoco.mjv_updateScene(model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
            mujoco.mjr_render(viewport, scene, context)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                               viewport, "P Pause    N/B Episode    Pfeile Einzelbild    R Kamera", "", context)
            if panel.height < h:
                mujoco.mjr_rectangle(mujoco.MjrRect(panel.left, 0, panel.width, h), .063, .098, .149, 1)
            mujoco.mjr_drawPixels(pixels.ravel(), None, panel, context)
            if capture:
                out = np.empty((h, w, 3), dtype=np.uint8)
                mujoco.mjr_readPixels(out.ravel(), None, mujoco.MjrRect(0, 0, w, h), context)
                if not recording:
                    import cv2
                    if not cv2.imwrite(str(capture), out[::-1, :, ::-1]):
                        raise OSError(capture)
                    return
                video.mux(stream.encode(av.VideoFrame.from_ndarray(out[::-1].copy(), format="rgb24")))
                playback.k += 1
                if playback.k == ep["length"]:
                    if playback.index == len(episodes)-1:
                        video.mux(stream.encode())
                        return
                    playback.switch(1)
                continue
            glfw.swap_buffers(window)
            if playback.paused:
                glfw.wait_events_timeout(.06)
            elif playback.origin is not None:
                wait = playback.origin + (k+1)/playback.fps - time.monotonic()
                if wait > 0:
                    glfw.wait_events_timeout(wait)
