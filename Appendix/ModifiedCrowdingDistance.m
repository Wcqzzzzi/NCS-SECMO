function CrowdDis = ModifiedCrowdingDistance(PopObj,FrontNo)
[N,M]    = size(PopObj);
CrowdDis = zeros(1,N);
Fronts   = setdiff(unique(FrontNo),inf);
for f = 1 : length(Fronts)
    Sol_in_Front = find(FrontNo==Fronts(f));
    Fmax  = max(PopObj(Sol_in_Front,:),[],1);
    Fmin  = min(PopObj(Sol_in_Front,:),[],1);
    for i = 1 : M    % The crowding distance is the cumulative  sum of the crowding distance of the two objective functions
        [~,Rank] = sortrows(PopObj(Sol_in_Front,i));
        CrowdDis(Sol_in_Front(Rank(1))) = CrowdDis(Sol_in_Front(Rank(1))) + 1;
        for j = 2 : length(Sol_in_Front)-1
            if Fmax(i) == Fmin(i)
                CrowdDis(Sol_in_Front(Rank(j))) = CrowdDis(Sol_in_Front(Rank(j)))+1;
            else
                CrowdDis(Sol_in_Front(Rank(j))) = CrowdDis(Sol_in_Front(Rank(j)))+(PopObj(Sol_in_Front(Rank(j+1)),i)-PopObj(Sol_in_Front(Rank(j-1)),i))/(Fmax(i)-Fmin(i));
            end
        end
    end
end
end