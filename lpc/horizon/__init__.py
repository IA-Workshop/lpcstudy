"""Find how long a forecast stays good.

The *horizon* is the number of steps until the error first exceeds a
tolerance. A forecast that is still good at the last step is *censored*: its
true horizon is longer than the record.

* ``crossing``: find how long a forecast stays inside a tolerance.
* ``survival``: estimate the share of forecasts that are still good after each
  time.
"""
