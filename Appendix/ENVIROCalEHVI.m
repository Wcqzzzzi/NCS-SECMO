function [PnewDec,newIndex] = ENVIROCalEHVI(RealFirstObj,Obj,MSE,S,S_S,Dec,randp)
EHVI=CalEHVI(RealFirstObj,Obj,MSE,S,S_S);
[~,sortIndex] = sort(EHVI,'descend');
ChoseMax=max([round(size(EHVI,1)*unifrnd(0,randp)),3]);
FnewIndex=sortIndex(1:ChoseMax);
DA=RealFirstObj;
dist_D=zeros(size(FnewIndex,1),size(DA,1));
for i = 1:  size(FnewIndex,1 )
    for j = 1:size(DA,1)
        dist_D(i,j) = norm(Obj(FnewIndex(i,1),:)-DA(j,:),2);
    end
end
DI = min(dist_D,[],2);
[sortedValues, sortedIndices] = sort(DI, 'descend');
topN = 3;
maxValues = sortedValues(1:topN); % 最大的五个值
maxIndices = sortedIndices(1:topN); % 对应的索引
SnewIndex=maxIndices;
newIndex=[FnewIndex(SnewIndex,1)];
PnewDec = Dec(newIndex,:);
PnewDec = unique(PnewDec,'rows');


end