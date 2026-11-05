from origami_tools.Origamis import KOrigami
from origami_tools.Utils import deg2rad



def test_ko_creation(show = False):
    # Create two Kresling origamis with different parameters, using differnet methods
    ko1 = KOrigami.from_h0_phi0(1.25, deg2rad(45), 8, 1, name="ko1")
    ko2 = KOrigami.from_h1_h2(2.0, 3.0, 6, 4, name="ko2")
    ko3 = KOrigami.from_dh_dphi(1, deg2rad(30), 8, 2, name="ko3")
    ko4 = KOrigami.from_l0_b0(1, 0.8, 5, 1, name="ko4")

    assert str(ko1) == "ko1 : n=8, l=1.672463193995557, b=1.309481170150005, r=1, h1=1.2500000000119538, h2=1.2500000000119538, m=1.0"
    assert ko1.color == "#404a49"
    assert ko2.color == "#846084"
    assert ko3.color == "#01ded2"
    assert ko4.color == "#5d08c0"
    assert str(ko2) == "ko2 : n=6, l=7.377991788884719, b=4.750288113698964, r=4, h1=2.000000000022172, h2=3.0000000094841717, m=1.0"
    assert str(ko3) == "ko3 : n=8, l=3.855709215204917, b=2.9920214876210265, r=2, h1=1.4129409547211305, h2=2.4129409446026884, m=1.0"
    assert str(ko4) == "ko4 : n=5, l=1, b=0.8, r=1, h1=0.6472667181293139, h2=0.6472667181293139, m=1.0"

    if show:
        ko1.show_3D()
        ko2.show_3D()
        ko3.show_3D()
        ko4.show_3D()

test_ko_creation(True)