"""Quick CPU-only consistency checks. Run: python runner/test_geometry.py"""
import numpy as np
rng=np.random.default_rng(2027)
for _ in range(1000):
 g=rng.normal(size=45);h=rng.normal(size=45)
 an=np.linalg.norm(g);bn=np.linalg.norm(h);a=bn/an
 d=np.linalg.norm(g/an-h/bn)
 rel=np.linalg.norm(g-h)/an
 assert np.isclose(rel*rel,(a-1)**2+a*d*d,rtol=1e-12,atol=1e-12)
 assert np.isclose(np.linalg.norm(g/an-7*g/np.linalg.norm(7*g)),0,atol=1e-10)
 assert np.isclose(np.linalg.norm(g-7*g)/np.linalg.norm(g),6,atol=1e-10)
print('1000 PASS: exact magnitude/direction decomposition and scale invariance')
