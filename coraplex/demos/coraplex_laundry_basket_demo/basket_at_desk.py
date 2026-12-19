"""
Runs the second half of the laundry basket demo in MuJoCo, see
:class:`demo.LaundryBasketAtDeskDemonstration`: the basket stands in front of the desk
already, and the HSR lifts a T-shirt out of it by the pinch
:class:`demo.AssumedLaundryGrasp` assumes on its highest point, without perception, and
drops it on the desk. Run it from this folder::

    python basket_at_desk.py
"""

from __future__ import annotations

from demo import LaundryBasketAtDeskDemonstration, main

# %% running in MuJoCo

if __name__ == "__main__":
    main(perceives=False, demonstration_type=LaundryBasketAtDeskDemonstration)
