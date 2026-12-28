#!/usr/bin/env python3
"""Dependency-free exact witness checks; not an exhaustive minimality proof."""
from math import comb,prod,isqrt
from itertools import product
from time import monotonic
START=monotonic()
CASES = [(141, 13707779330338448160260, 92), (142, 20802890526782891193381, 37), (143, 12222952933197628394500, 13), (144, 39071209540312559960126, 62), (145, 9216419938873357047552, 52), (146, 9428324015146878167625, 73), (147, 8462483593895926400016, 57), (148, 9861606553101110511627, 11), (150, 635423693674165401600036, 36), (152, 108134541121419703320651, 75), (153, 391064794734103732836752, 32), (154, 6522652645853876376768153, 153), (155, 67165651568224567200150, 150), (156, 12793466329289623819086400, 64), (165, 83261239178864222126784512, 137), (168, 41933104916394996905545792, 64), (173, 27810398416234464325036, 91)]

def vp(n,p):
    assert n>0
    v=0
    while n%p==0:n//=p;v+=1
    return v

def vf(n,p):
    v=0
    while n:n//=p;v+=n
    return v

def failures(k,n):
    ps=[p for p in range(2,k+1) if all(p%d for d in range(2,isqrt(p)+1))]
    # For p>k at most one window member is a multiple and its valuation
    # survives dividing by k!, so only the listed primes can cause failure.
    return [i for i in range(k) if any(vp(n-i,p)>vf(n,p)-vf(k,p)-vf(n-k,p) for p in ps)]

for k,n,e in CASES:
    assert n>=2*k and failures(k,n)==[e]
    B=comb(n,k)
    assert [i for i in range(k) if B%(n-i)]==[e]
assert len(CASES)==17 and not failures(2,4)==[]
print("17/17 #1063 endpoint witnesses PASS (valuation and direct integer checks).")
def polynomial(centers):
 p=[1]
 for j in centers:
  q=[0]*(len(p)+1)
  for i,a in enumerate(p):q[i]+=a;q[i+1]-=j*a
  p=q
 p[-1]-=1
 return p
def det(A):
 A=[r[:] for r in A];n=len(A);d=1;sign=1
 for k in range(n-1):
  if A[k][k]==0:
   r=next((i for i in range(k+1,n)if A[i][k]),None)
   if r is None:return 0
   A[r],A[k]=A[k],A[r];sign=-sign
  pivot=A[k][k]
  for i in range(k+1,n):
   for j in range(k+1,n):
    v=A[i][j]*pivot-A[i][k]*A[k][j];assert v%d==0;A[i][j]=v//d
   A[i][k]=0
  d=pivot
 return sign*A[-1][-1]
def res(m,n):
 p=polynomial(range(1,m+1));q=polynomial(range(0,-n,-1))
 mat=[[0]*i+p+[0]*(n-1-i)for i in range(n)]+[[0]*i+q+[0]*(m-1-i)for i in range(m)]
 return det(mat)
for m,n in product(range(1,13),repeat=2):
 r=res(m,n);assert r and abs(r)<=2**min(m,n)*(m+n)**(m*n)
assert [abs(res(m,n))for m,n in [(1,1),(2,2),(2,3),(3,2)]]==[1,4,11,101]
assert res(2,3)==11 and res(3,2)==101
assert res(4,6)==res(6,4)==4175411480106556
assert res(4,6)%289==0 and res(4,6)%4913!=0
for p,bs in [(11,[3,5,8]),(17,[2,6,12,16])]:
    assert all(prod(range(a,b))%p==1 for a,b in zip(bs,bs[1:]))
def ok(m,n,x,p):return prod(range(x,x+m))%p==prod(range(x+m,x+m+n))%p==1
assert [x for x in range(289) if ok(4,6,x,289)]==[172]
assert [x for x in range(289) if ok(6,4,x,289)]==[108]
assert not any(ok(4,6,x,289) and ok(6,4,x+4,289) for x in range(289))
print("144/144 #1056 resultants PASS; historical and incompatible prime-square lifts PASS.")
print(f"Elapsed {monotonic()-START:.3f} s. Finite witnesses only; read the papers for proof scope.")
