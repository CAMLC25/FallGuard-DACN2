import numpy as np

from scripts import annotate_gait
from scripts.evaluate_gait import repeatability_by_person


def test_annotator_marks_and_corrects_contacts_with_frame_navigation(monkeypatch):
    class Capture:
        def set(self, _property, _index):
            pass

        def read(self):
            return True, np.zeros((108, 192, 3), dtype=np.uint8)

    keys = iter(map(ord, 'kiLdrxdroS'))
    for name in ('namedWindow', 'resizeWindow', 'imshow', 'destroyAllWindows'):
        monkeypatch.setattr(annotate_gait.cv2, name, lambda *args: None)
    monkeypatch.setattr(annotate_gait.cv2, 'getWindowProperty', lambda *args: 1.)
    monkeypatch.setattr(annotate_gait.cv2, 'waitKey', lambda _delay: next(keys))
    first, last, marks = annotate_gait.mark_in_window(Capture(), 30, {})
    assert (first, last) == (10, 12)
    assert marks == {('L', 10), ('R', 12)}


def test_repeatability_uses_valid_paired_runs_for_each_person():
    def run(person, annotated, measured):
        return {'segment': {'person_id': person},
                'annotated': {'cadence': annotated, 'stride_cv_percent': None},
                'measured': {'cadence': measured, 'stride_cv_percent': None}}

    rows = [run('P01', 110., 112.), run('P01', 114., 116.), run('P01', 108., None), run('P02', 95., 94.)]
    result = repeatability_by_person(rows)
    assert result['P01']['runs'] == 3
    assert result['P01']['cadence']['paired_runs'] == 2
    assert result['P01']['cadence']['error_sd'] == 0
    assert result['P02']['cadence']['measured_sd'] is None
    assert result['P01']['stride_cv_percent']['paired_runs'] == 0
