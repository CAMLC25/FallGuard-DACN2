import threading
from fallguard.capture import LatestCapture


def test_capture_keeps_only_latest_and_releases():
    class Camera:
        def __init__(self): self.n=0;self.released=False
        def read(self):
            self.n+=1
            return (True,self.n) if self.n<=100 else (False,None)
        def release(self): self.released=True
    camera=Camera();reader=LatestCapture(camera)
    reader.thread.join(timeout=2)
    ok,frame,t=reader.read()
    assert ok and frame==100 and t>0
    assert reader.read()==(False,None,None)
    reader.close()
    assert camera.released


def test_stop_interrupts_waiting_consumer():
    class Camera:
        def __init__(self): self.release_read=threading.Event()
        def read(self): self.release_read.wait(2);return False,None
        def release(self): pass
    camera=Camera();reader=LatestCapture(camera)
    stop=threading.Event();stop.set()
    assert reader.read(stop)==(False,None,None)
    camera.release_read.set();reader.close()
