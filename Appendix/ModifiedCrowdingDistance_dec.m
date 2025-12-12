function CrowdDis = ModifiedCrowdingDistance_dec(Pop_dec,FrontNo,functionvalue)
N    = size(Pop_dec,1);
CrowdDis = zeros(1,N);
Fronts   = setdiff(unique(FrontNo),inf);
for f = 1 : length(Fronts)
    Sol_in_Front = find(FrontNo==Fronts(f));
    [~,Rank] = sortrows(functionvalue(Sol_in_Front,1));
    if length(Sol_in_Front)-1==0
        CrowdDis(Sol_in_Front(Rank(1))) = CrowdDis(Sol_in_Front(Rank(1)))+1;
    else
        CrowdDis(Sol_in_Front(Rank(1))) = CrowdDis(Sol_in_Front(Rank(1))) + 1;
        CrowdDis(Sol_in_Front(Rank(end))) = CrowdDis(Sol_in_Front(Rank(end))) + 1;
        for j = 2 : length(Sol_in_Front)-1
            CrowdDis(Sol_in_Front(Rank(j))) = (pdist2(Pop_dec(Sol_in_Front(Rank(j)),:),Pop_dec(Sol_in_Front(Rank(j-1)),:),'hamming')+ ...
                pdist2(Pop_dec(Sol_in_Front(Rank(j)),:),Pop_dec(Sol_in_Front(Rank(j+1)),:),'hamming'))/2;
        end
    end
end
end