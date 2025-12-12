function POP = EnvironmentalSelectionDLE(POP, N, Z, Zmin, initialE, epsn)
[POP.D, uniqueIdx] = unique(POP.D, 'rows', 'stable');
POP.F = POP.F(uniqueIdx,:);
POP.cV = POP.cV(uniqueIdx,:);
POP.C = POP.C(uniqueIdx,:);
POP.MSE = POP.MSE(uniqueIdx,:);
[~, nCon] = size(POP.cV);
ConVio    = max(0, POP.cV);
if sum(sum(ConVio<=epsn, 2)==nCon) > N
    tmp        = sum(ConVio<=epsn, 2)==nCon;
    POP.D = POP.D(logical(tmp), :);
    POP.F = POP.F(logical(tmp), :);
    POP.cV = POP.cV(logical(tmp), :);
    POP.C = POP.C(logical(tmp), :);
    POP.MSE = POP.MSE(logical(tmp), :);
    CV         = sum(max(0,POP.cV)./initialE, 2)./nCon;
    [FrontNo, MaxFNo]    = NDSort([POP.F, CV], N);
    Next                 = false(1, length(FrontNo));
    Next(FrontNo<MaxFNo) = true;
    Last               = find(FrontNo==MaxFNo);
    pop1 = POP.F(Next, :);
    pop2 = POP.F(Last, :);
    Choose             = LastSelection(pop1, pop2, N-sum(Next), Z, Zmin);
    Next(Last(Choose)) = true;
    POP.D        = POP.D(Next,:);
    POP.F        = POP.F(Next,:);
    POP.cV       = POP.cV(Next,:);
    POP.C        = POP.C(Next,:);
    POP.MSE      = POP.MSE(Next,:);
else
    CV         = sum(max(0, POP.cV)./initialE, 2)./nCon;
    [~, rank]  = sort(CV);
    [~, sortedIndices] = sort(rank);
    topNIndices = sortedIndices(1:N);
    POP.D        = POP.D(topNIndices,:);
    POP.F        = POP.F(topNIndices, :);
    POP.cV       = POP.cV(topNIndices,:);
    POP.C        = POP.C(topNIndices,:);
    POP.MSE        = POP.MSE(topNIndices,:);
end
end

function Choose = LastSelection(PopObj1, PopObj2, K, Z, Zmin)
PopObj = [PopObj1; PopObj2];
[N, M] = size(PopObj);
N1     = size(PopObj1, 1);
N2     = size(PopObj2, 1);
NZ     = size(Z, 1);
Extreme = zeros(1, M);
w       = zeros(M) + 1e-6 + eye(M);
for i = 1 : M
    [~, Extreme(i)] = min(max(PopObj./repmat(w(i, :), N, 1), [], 2));
end
Hyperplane = PopObj(Extreme,:)\ones(M, 1);
a = 1./Hyperplane;
if any(isnan(a))
    a = max(PopObj, [], 1)';
end
PopObj = (PopObj - repmat(Zmin, N, 1))./repmat(a' - Zmin, N, 1);
Cosine   = 1 - pdist2(PopObj, Z, 'cosine');
Distance = repmat(sqrt(sum(PopObj.^2, 2)), 1, size(Z, 1)).*sqrt(1 - Cosine.^2);
[d, pi]  = min(Distance', [], 1);
rho = zeros(1, NZ);
if N1 > 0
    temp = tabulate(pi(1:N1));
    rho(temp(:, 1)) = temp(:, 2);
end
Choose  = false(1, N2);
Zchoose = true(1, NZ);
while sum(Choose) < K
    Temp = find(Zchoose);
    Jmin = find(rho(Temp)==min(rho(Temp)));
    j    = Temp(Jmin(randi(length(Jmin))));
    I    = find(Choose==0 & pi(N1 + 1:end)==j);
    if ~isempty(I)
        if rho(j) == 0
            [~, s] = min(d(N1 + I));
        else
            s = randi(length(I));
        end
        Choose(I(s)) = true;
        rho(j) = rho(j) + 1;
    else
        Zchoose(j) = false;
    end
end
end