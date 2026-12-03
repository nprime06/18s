import numpy as np, sys
def spi(H,s,maxit=500):
    for _ in range(maxit):
        t=np.sign(H@s); t[t==0]=s[t==0]
        if np.array_equal(t,s): break
        s=t
    return s
def flip(H,s):  # greedy single-flip ascent of s^T H s (zero-diag part decides)
    while True:
        f=s*(H@s)-np.diag(H)       # gain of flipping j: -4 s_j (Hs)_j + 4H_jj
        gain=-4*f
        j=np.argmax(gain)
        if gain[j]<=1e-12: return s
        s=s.copy(); s[j]*=-1
