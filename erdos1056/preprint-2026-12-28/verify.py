"""Exact Sylvester determinants; finite implementation controls, not the all-length proof."""
from itertools import product
import sys
assert sys.argv[1:]==['--verify']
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
print('144 exact nonzero resultants and bounds; 4 examples PASS')
