"""Exact sRGB tokens. Lightness is checked against the white substrate, as agreed."""
ROLES=('HERO','ACCENT','BASELINE','INK','LINK','MUTED','GUIDE','TINT')
WHITE='#FFFFFF'
DIVIDER='#CBD5E1'
PALETTES={name:dict(zip(ROLES,('#'+k for k in colours.split()),strict=True)) for name,colours in [
 ('Palette_1_Sapphire_and_AmberGold','1D5B9B C9822B 6E8094 182433 CBD5E1 94A3B8 DCE3EC EBF2F9'),
 ('Palette_2_IndigoPlum_and_SteelBlue','5E3C88 336B9B 7B8898 1C2331 D0D8E2 9AA6B5 DFE4EC F2EFF8'),
 ('Palette_3_CognacAmber_and_PrussianNavy','C26D27 26547C 6E8296 16263B CFD8E2 94A3B8 DCE3EC FAF3EB')]}
globals().update(next(iter(PALETTES.values())))
def lightness(p):
    import numpy as np
    # CIE Lab, D65 reference. The matrix rows are normalised by the
    # white point. All projections operate on linear-light sRGB.
    xyz=np.array([[.4124564,.3575761,.1804375],[.2126,.7152,.0722],[.0193339,.1191920,.9503041]])
    def linear(color):
        v=np.array(list(bytes.fromhex(color[1:])))/255.
        return np.where(v>.04045,((v+.055)/1.055)**2.4,v/12.92)
    def lab(x):
        r=xyz@x/xyz.sum(axis=1)
        a,b,c=np.where(r>(6/29)**3,np.cbrt(r),r*(29/6)**2/3+4/29)
        return np.array([116*b-16,500*(a-b),200*(b-c)])
    # Machado, Oliveira & Fernandes (2009), severity 1.0.
    projections={
        'Protanopia':[[.152286,1.052583,-.204868],[.114503,.786281,.099216],[-.003882,-.048116,1.051998]],
        'Deuteranopia':[[.367322,.860646,-.227968],[.280085,.672501,.047413],[-.011820,.042940,.968881]],
        'Tritanopia':[[1.255528,-.076749,-.178779],[-.078411,.930809,.147602],[.004733,.691367,.303900]]}
    focus=('HERO','ACCENT','BASELINE','INK','MUTED')
    def test(matrix):
        obs={k:lab(np.clip(matrix@linear(p[k]),0,1)) for k in focus}
        return dict(hero_accent_deltaE76=float(np.linalg.norm(obs['HERO']-obs['ACCENT'])),
            smallest_foreground_deltaL_on_white=min(float(100-v[0]) for v in obs.values()))
    delta={k:float(100-lab(linear(p[k]))[0]) for k in p}
    pair=abs(delta['HERO']-delta['ACCENT'])
    cv={name:test(np.asarray(m)) for name,m in projections.items()}
    if min(delta[k] for k in focus)<22 or any(v['smallest_foreground_deltaL_on_white']<22 or v['hero_accent_deltaE76']<5 for v in cv.values()):
        raise ValueError('Foreground separation')
    return dict(sRGB=p,deltaL_on_white={k:delta[k] for k in focus},minimum_on_white=min(delta[k] for k in focus),
        low_contrast_structural_tints_only={k:v for k,v in delta.items() if k not in focus},
        hero_accent_deltaL=pair,hero_accent_at_least_22=pair>=22,foreground_on_white_pass=True,
        simulations=cv,description='Machado 100% on linear RGB. Engineering screen: foreground vs white >= 22 L*, pairwise simulated CIE76 distance >= 5 with redundant shape and line coding. No human evaluation implied.')
