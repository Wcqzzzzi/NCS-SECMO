function [POP,ping_num] = EnvironmentalSelec5realE(POP,  initialE, epsn,S,S_S,RealFirstObj,flag,randp)
[POP.D, uniqueIdx] = unique(POP.D, 'rows', 'stable');
POP.F = POP.F(uniqueIdx,:);
POP.cV = POP.cV(uniqueIdx,:);
POP.C = POP.C(uniqueIdx,:);
POP.MSE = POP.MSE(uniqueIdx,:);
N=3;
[~, nCon] = size(POP.cV);
ConVio    = max(0, POP.cV);
if flag==0
    if sum(sum(ConVio<=epsn, 2)==nCon) >= N
        tmp        = sum(ConVio<=epsn, 2)==nCon;
        POP.D = POP.D(logical(tmp), :);
        POP.F = POP.F(logical(tmp), :);
        POP.cV = POP.cV(logical(tmp), :);
        POP.C = POP.C(logical(tmp), :);
        POP.MSE = POP.MSE(logical(tmp), :);
        CV         = sum(max(0,POP.cV)./initialE, 2)./nCon;
        nn1=size(POP.F,1);
        [FrontNo,~] = NDSort1(POP.F,CV,nn1);
        pop1=POP.F(FrontNo==1,:);
        nnn=size(pop1,1);
        if nnn>=N
            [~, rank]  = sort(CV);
            [~, sortedIndices] = sort(rank);
            topNIndices = sortedIndices(1:N);
            POP.D        = POP.D(topNIndices,:);
            POP.F        = POP.F(topNIndices, :);
            POP.cV       = POP.cV(topNIndices,:);
            POP.C        = POP.C(topNIndices,:);
            POP.MSE        = POP.MSE(topNIndices,:);
        else
            POP1.D=POP.D(FrontNo==1,:);
            POP1.F=POP.F(FrontNo==1,:);
            POP1.C=POP.C(FrontNo==1,:);
            POP1.cV=POP.cV(FrontNo==1,:);
            POP1.MSE=POP.MSE(FrontNo==1,:);
            POP2.D = POP.D(FrontNo ~= 1, :);
            POP2.F = POP.F(FrontNo ~= 1, :);
            POP2.C = POP.C(FrontNo ~= 1, :);
            POP2.cV = POP.cV(FrontNo ~= 1, :);
            POP2.MSE = POP.MSE(FrontNo ~= 1, :);
            CV    = sum(max(0,POP2.cV)./initialE, 2)./nCon;
            [~, rank]  = sort(CV);
            [~, sortedIndices] = sort(rank);
            topNIndices = sortedIndices(1:N-nnn);
            POP22.D        = POP2.D(topNIndices,:);
            POP22.F        = POP2.F(topNIndices, :);
            POP22.cV       = POP2.cV(topNIndices,:);
            POP22.C        = POP2.C(topNIndices,:);
            POP22.MSE        = POP2.MSE(topNIndices,:);
            POP.D        = [POP1.D;POP22.D ];
            POP.F        = [POP1.F;POP22.F];
            POP.cV       = [POP1.cV;POP22.cV];
            POP.C        = [POP1.C;POP22.C ];
            POP.MSE        = [POP1.MSE;POP22.MSE ];
        end
        ping_num=N;
    else
        CV         = sum(max(0, POP.cV)./initialE, 2)./nCon;
        [~, rank]  = sort(CV);
        [~, sortedIndices] = sort(rank);
        topNIndices = sortedIndices(1:N);
        POP.D        = POP.D(topNIndices,:);
        POP.F        = POP.F(topNIndices, :);
        POP.cV       = POP.cV(topNIndices,:);
        POP.C        = POP.C(topNIndices,:);
        POP.MSE       = POP.MSE(topNIndices,:);
        ping_num=N;
    end
end
if flag==1
    if sum(sum(ConVio<=epsn, 2)==nCon) >= N
        tmp        = sum(ConVio<=epsn, 2)==nCon;
        POP.D = POP.D(logical(tmp), :);
        POP.F = POP.F(logical(tmp), :);
        POP.cV = POP.cV(logical(tmp), :);
        POP.C = POP.C(logical(tmp), :);
        POP.MSE = POP.MSE(logical(tmp), :);
        CV         = sum(max(0,POP.cV)./initialE, 2)./nCon;
        [PnewDec,newIndex] = ENVIROCalEHVI(RealFirstObj,POP.F,POP.MSE,S,S_S,POP.D,randp);
        POP.D=PnewDec;
        POP.F=POP.F(newIndex,:);
        POP.C=POP.C(newIndex,:);
        POP.cV=POP.cV(newIndex,:);
        POP.MSE=POP.MSE(newIndex,:);
        ping_num=N;
    else
        CV         = sum(max(0, POP.cV)./initialE, 2)./nCon;
        [~, rank]  = sort(CV);
        [~, sortedIndices] = sort(rank);
        topNIndices = sortedIndices(1:N);
        POP.D        = POP.D(topNIndices,:);
        POP.F        = POP.F(topNIndices, :);
        POP.cV       = POP.cV(topNIndices,:);
        POP.C        = POP.C(topNIndices,:);
        POP.MSE       = POP.MSE(topNIndices,:);
        ping_num=N;
    end
end
end
