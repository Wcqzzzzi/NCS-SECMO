function [A11,A1,FE]=NCS_SECMO_EA(label,Cons,subnetwork_genes,subnetwork_adjacency,CC)
tic;
D=size(Cons,2);
maxFE = 150;
popsize   = 36;
problem.M       = 3;
problem.D       = D;
problem.lower   = zeros(1,problem.D);
problem.upper   = ones(1,problem.D);
lu=[ problem.lower; problem.upper];
wmax = 20;
N = popsize;
M = problem.M;
problem.N=N;
cp= 5;
LB = 0.5;
UB = 1.2;
nSample=10000;
randp = 0.3;
pool_size = 5;
model_pool = cell(pool_size, M); % model pool
FE=0;
[Z,N]         = UniformPoint(N,M);
matrix = randi([0, 1], N, D);
for i = 1:D
    if sum(matrix(:, i)) == 0
        row_idx = randi([1, N]); 
        matrix(row_idx, i) = 1;
    end
end
A1.D=matrix;
A1.F=Calobj(A1.D,label,Cons,subnetwork_genes,subnetwork_adjacency,CC);
A1.cV=Calcv(A1.D,Cons);
A1.C = A1.cV;
FE=FE+size(A1.D,1);
iter = 0;
[initialE, ~] = max(max(0,A1.cV), [], 1);
initialE(initialE==0) = 1;
NN=3;
Lowb = LB .*ones(1,problem.M);
Upb  = UB .*ones(1,problem.M);
S    = UniformPoint(nSample,problem.M,'Latin');
S    =S.*repmat(Upb-Lowb,nSample,1)+repmat(Lowb,nSample,1);
S_S = zeros(nSample,nSample);
for i = 1 : nSample
    y        = sum(repmat(S(i,:),nSample,1)-S<=0,2) == problem.M;
    S_S(i,y) = 1 ;
end
while FE<maxFE
    A1.MSE           = zeros(size(A1.D,1),problem.M);
    AB=FE-size(A1.D,1)+1;AC=maxFE-size(A1.D,1)+1;
    epsn       = ReduceBoundary(initialE, ceil(AB/NN), ceil(AC/NN)-1, cp);
    PopDec=A1.D;
    [Train_A, Test_A] = DataDivisionN(A1);
    Center_num = ceil((size(Train_A.D, 1)));
    [Network, model_pool] = ModelIntegrateN(Train_A, Test_A, Center_num, model_pool, pool_size, problem.lower, problem.upper);
    PopDec = ArrrayNormalization(PopDec, problem.lower, problem.upper);
    PopObj = zeros(size(PopDec,1),M);
    [PopObj, MSE] = HeteEnsemblePredict(PopDec, Network);
    [RealFrontNo,~] = NDSort(Train_A.F,1);
    RealFirstObj = Train_A.F((RealFrontNo==1),:);
    w = 1;
    while w <= wmax
        A11=A1;
        MatingPool = TournamentSelection(2, N,sum(max(0, A11.cV-epsn), 2));
        Off.D = OperatorGA11(A11.D(MatingPool,:),{0.9,30,1/D,20});
        PopDec = [PopDec; Off.D];
        [Ni,~]  = size(PopDec);
        PopObj = zeros(Ni,M);
        MSE    = zeros(Ni,M);
        [PopObj, MSE] = HeteEnsemblePredict(PopDec, Network);
        PopcV=Calcv(PopDec,Cons);
        PopC=PopcV;
        Zmin       = min([PopObj(sum(max(0, PopcV)<=epsn, 2)==size(PopcV, 2),:)], [], 1);
        POP.D = PopDec;
        POP.F = PopObj;
        POP.cV = PopcV;
        POP.C = PopC;
        POP.MSE = MSE;
        POP = EnvironmentalSelectionDLE(POP, N, Z, Zmin, initialE, epsn);
        PopObj = [];
        MSE = [];
        [POP.F, MSE] = HeteEnsemblePredict(POP.D, Network);
        POP.MSE = MSE;
        POP.cV=Calcv(POP.D,Cons);
        POP.C=PopcV;
        A11=POP;
        w = w+1;
    end
    
    if (FE-36)/(maxFE-36) >= 0.8
        flag = 1;
    else
        flag = 0;
    end
    [POP1,ping_num] = EnvironmentalSelec5realE(POP, initialE, epsn,S,S_S,RealFirstObj,flag,randp);
    POP1.F =Calobj(POP1.D,label,Cons,subnetwork_genes,subnetwork_adjacency,CC);
    POP1.cV=Calcv(POP1.D,Cons);
    POP1.C=POP1.cV;
    FE=FE+size(POP1.D,1);
    POP.D = [A1.D; POP1.D];
    POP.F = [A1.F; POP1.F];
    POP.cV = [A1.cV; POP1.cV];
    POP.C = [A1.C; POP1.C];
    POP.MSE = [A1.MSE; POP1.MSE];
    A1 = EnvironmentalSelectionDLE(POP, N, Z, Zmin, initialE, epsn);
    iter=iter+1;
    epsnnn(iter,:) = epsn ;
    pingnummm(iter,:) =ping_num ;
    elapsedTime = toc;
    if elapsedTime >= 4* 3600
        break;
    end
    pause(1);
end
end

