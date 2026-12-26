"""Name what limits a forecast: the repair that is predicted to help most.

A *repair* changes one thing in the measurement: a second sensor, a longer
window of readings, less noise, or a longer record. The method predicts the
error of the forecast after each repair, before it makes any forecast. The
*cause* is the repair with the smallest predicted error.

* ``windows``: fit a state to the readings of any window, and predict the error
  of a forecast from that fit.
* ``rehearsal``: predict the error of an analog forecast, by a search among the
  stored moments near the present one.
* ``hindcast``: estimate how much wrong equations miss, from physics forecasts
  of the stored moments.
* ``local_miss``: estimate that miss near a state, with a smoother that the
  record chooses.
* ``naming``: choose the repair, or say that two repairs help about equally.
"""
