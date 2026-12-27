"""Run: python demo.py"""
from options import (asian_mc, crr_price, european_mc, greeks, implied_vol, price)

S, K, T, r, sigma = 100.0, 105.0, 0.5, 0.04, 0.25

print(f"Contract: S={S} K={K} T={T} r={r} sigma={sigma}\n")
print("1. European prices, three independent methods")
for kind in ("call", "put"):
    bs = price(S, K, T, r, sigma, kind)
    tree = crr_price(S, K, T, r, sigma, kind, steps=2000)
    mc, se = european_mc(S, K, T, r, sigma, kind, n_paths=400_000, seed=1)
    print(f"   {kind:4s}  Black-Scholes {bs:.4f} | tree {tree:.4f} | MC {mc:.4f} +/- {se:.4f}")

print("\n2. Greeks (call)")
for name, val in greeks(S, K, T, r, sigma, "call").items():
    print(f"   {name:6s} {val: .5f}")

print("\n3. Early exercise premium (put)")
eu = crr_price(S, K, T, r, sigma, "put", steps=2000)
am = crr_price(S, K, T, r, sigma, "put", steps=2000, american=True)
print(f"   European {eu:.4f} | American {am:.4f} | premium {am - eu:.4f}")

eu = crr_price(S, K, T, r, sigma, "call", q=0.08, steps=2000)
am = crr_price(S, K, T, r, sigma, "call", q=0.08, steps=2000, american=True)
print(f"   Call with an 8% dividend yield: European {eu:.4f} | American {am:.4f} | premium {am - eu:.4f}")

print("\n4. Implied vol round trip")
p = price(S, K, T, r, 0.3173, "call")
print(f"   price {p:.4f} -> implied vol {implied_vol(p, S, K, T, r, 'call'):.6f} (true 0.3173)")

print("\n5. Arithmetic Asian call with a geometric control variate")
res = asian_mc(S, K, T, r, sigma, "call", n_paths=50_000, seed=1)
print(f"   plain MC     {res['plain']:.4f} +/- {res['plain_se']:.4f}")
print(f"   with control {res['price']:.4f} +/- {res['se']:.4f}")
print(f"   variance cut by a factor of {res['variance_reduction']:.0f}")
