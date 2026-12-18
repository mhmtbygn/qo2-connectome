function [M,sector,parts] = omega(A,B,ids,z,n)
% z is a row of one-letter elements. ids are one-based AO atom labels.
ids=ids(:); local=ids==ids'; U=B-A; V=B.*~local; J=U.*~local;
el=reshape(z(ids),[],1); w=sqrt(accumarray(ids,sum(V.^2,2))); w=w(ids);
M=cat(3,U.*local,J);
for e='HCNOF'
 h=double(el==e); M=cat(3,M,U.*local.*h,J.*(h+h'));
end
sym=@(X)(X+X')/2;
for R={sym(V*J),J*J,sym(V*(U.*local)),U*U}
 T=R{1}; M=cat(3,M,T.*local,T.*~local);
end
M=cat(3,M,U.*(w+w').*local,J.*(w+w'),V*J*V,sym(V*V*J),J*J*J,sym(V*V*(U.*local)));
[C,E]=eig(sym(B)); [~,idx]=sort(diag(E)); P=C(:,idx(1:n))*C(:,idx(1:n))'; Q=eye(size(P))-P;
sector=zeros(size(B,1),size(B,2),78);
for k=1:26
 T=M(:,:,k); sector(:,:,k)=P*T*P; sector(:,:,26+k)=Q*T*Q;
 sector(:,:,52+k)=T-P*T*P-Q*T*Q;
end
D=B.*local; parts=[trace(D^3),3*trace(D*V^2),trace(V^3)];
end
