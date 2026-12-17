"""Camera abstraction: Picamera2 on the Pi, OpenCV VideoCapture elsewhere."""
import cv2
from config import FRAME_SIZE, CAMERA_ROTATE_180, LOW_LIGHT_BOOST

class Camera:
    def __init__(self):
        self.pi = None
        try:
            from picamera2 import Picamera2
            self.pi = Picamera2()
            from libcamera import Transform
            tr = Transform(hflip=1, vflip=1) if CAMERA_ROTATE_180 else Transform()
            self.pi.configure(self.pi.create_video_configuration(
                main={"size": FRAME_SIZE, "format": "RGB888"}, transform=tr))
            self.pi.start()
            try:
                from libcamera import controls
                ctl = {"AfMode": controls.AfModeEnum.Continuous}
                if LOW_LIGHT_BOOST:
                    ctl.update({"AeExposureMode": controls.AeExposureModeEnum.Long,
                                "ExposureValue": 1.0,
                                "FrameDurationLimits": (33333, 100000)})   # allow up to 1/10 s exposure
                self.pi.set_controls(ctl)
            except Exception as e:
                print("[camera] controls not applied:", e)
        except Exception:
            self.pi = None
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])

    def read(self):
        """Return a BGR frame (or None)."""
        if self.pi:
            # 'RGB888' in libcamera is already BGR byte order for OpenCV
            return self.pi.capture_array()
        ok, frame = self.cap.read()
        if ok and CAMERA_ROTATE_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        return frame if ok else None

    def close(self):
        if self.pi:
            self.pi.stop()
        else:
            self.cap.release()
