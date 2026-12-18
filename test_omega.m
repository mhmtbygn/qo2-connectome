load fixture.mat
[M,S,parts]=omega(A,B,ids,z,n);
assert(max(abs(S(:)-expected(:)))<1e-9)
assert(abs(sum(parts)-trace(B^3))<1e-8)
