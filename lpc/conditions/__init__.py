"""Measure the four local predictability conditions of a state.

* *Recurrence*: how near is the most similar past? (``lpc.forecast.analog``)
* *Observability*: how well does the signal show the hidden state?
* *Instability*: how fast do small errors grow?
* *Noise sensitivity*: how far does noise move the match? (also ``analog``)

``observability`` and ``instability`` compute the second and the third.
``local_dimension`` estimates the dimension of the attractor around a state.
``exact`` gives the exact conditions, from the true state, and
``lpc.blend.profile`` estimates them from the signal alone.

The functions take states in *physical* coordinates, unless a docstring says
otherwise. The gain and the observability factor use *whitened* states (scaled
to unit covariance) and *normalized* observations (``x / sigma_x``). Thus they
are dimensionless, and they are comparable between systems. Time is in steps
(30 steps = 1 Lyapunov time).
"""
