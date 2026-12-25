"""Test the equations with a long window of the signal.

This is the *long-window method*. It is separate from the blend of the other
folders, and none of them imports it. It fits the state to each sample of
several Lyapunov times, and asks if the equations explain the samples.

* ``window_fit``: fit the state to every sample of a long window, and test the
  equations.
* ``parameter_fit``: correct the parameters of the equations from the stored
  data.
* ``correction``: decide if the equations are right, or what change makes
  them right.
* ``settings``: the limits of the verdict and the tuning numbers of the fits.
* ``trust``: state how far ahead the equations can be trusted, and what ends a
  forecast.
"""
