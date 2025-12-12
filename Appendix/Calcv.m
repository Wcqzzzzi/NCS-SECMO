function CV=Calcv(pop,Cons)
%% 函数值
pop(pop>0.5)=1;
pop(pop<=0.5)=0;
ind=pop';
cv=Cons*ind;
CV=sum(cv<1,1)';
end

