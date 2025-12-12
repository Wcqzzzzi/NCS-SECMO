function[A1, Half] = Generator_c2ode(A1,popsize,Model,wmax,bound,D,Cons,label,VAR,problem,subnetwork_genes,subnetwork_adjacency,CC)





w = 1;
N=size(A1.D,1);
n = size(A1.D,2);
m = size(A1.C,2);
minVar = bound(1,:);
maxVar = bound(2,:);
while w <= wmax

 
      
%     if std(A1.cV) <1.e-8 && isempty(find(A1.cV==0,1))
%         A1.D = repmat(minVar,popsize,1)+rand(popsize,D).*repmat((maxVar-minVar),popsize,1);
%             [U_F,~] = RBFInterp(A1.D , para_obj,0);
%     [U_C,~] = RBFInterp(A1.D , para_con,0);
%     U_FCV1 = [U_F,U_C];
%     A1.F = U_FCV1(:,1:2);
%     temp_V1 = max(0,U_FCV1(:,3:end));
%     A1.cV = sum(temp_V1,2); 
%     end

    
%     trial = zeros(3*popsize,n);
%      trial = zeros(4*popsize,n);
     trial = zeros(2*popsize,n);
    sizepop = popsize;%size(pop,1);
        index = find(A1.cV == 0);
        if ~isempty(index)
            Best_solution = A1.D(index,:);
        else
            [~,bestid] = min(A1.cV);
            Best_solution = A1.D(bestid,:);
        end
    
%         nSort  = size(A1.F,1);
%        [FrontNo,~] = ENS_SS(A1.F,nSort);
       
%         [FrontNo,~] = NDSort1(A1.F,A1.cV,size(A1.F,1));
%         test=A1.D(FrontNo==1,:);
        
    for i = 1:popsize

 [FrontNo,~] = NDSort1(A1.F,A1.cV,size(A1.F,1));
        test=A1.D(FrontNo==1,:);

%         Offspring = BinaryCrossover(A1.D(i,:),test(randi(size(test, 1)), :));
         Offspring = BinaryCrossover1(A1.D(i,:),test(randi(size(test, 1)), :));
        Offspring = BinaryMutation(Offspring);
        trial(2*(i-1)+1, :) =Offspring(1,:);
%         trial(4*(i-1)+1, :) =Offspring(1,:);
%         trial(4*(i-1)+2, :) =Offspring(2,:);


       
      idx = [1:i-1, i+1:size(A1.D, 1)];
      random_row = idx(randi(length(idx)));
      selected_row = A1.D(random_row, :);
%         Offspring2 = BinaryCrossover(A1.D(i,:),selected_row);
         Offspring2 = BinaryCrossover1(A1.D(i,:),selected_row);
        Offspring2 = BinaryMutation(Offspring2);
        trial(2*(i-1)+2, :) =Offspring2(1,:);
%        trial(4*(i-1)+3, :) =Offspring2(1,:);
%         trial(4*(i-1)+4, :) =Offspring2(2,:);

%         v=A1.D(i,:)+rand*(A1.D(xr1,:)-A1.D(i,:))+F*(A1.D(xr2,:)-A1.D(xr3,:));
%         v = Repair(v, bound);
%         trial(3*(i-1)+3, :) = v;
%         
    end
    
%     [U_F,~] = RBFInterp(trial , para_obj,0);
%     [U_C,~] = RBFInterp(trial , para_con,0);
 for i1 = 1:size(trial,1)
            for j = 2
%                 [OffspringObj(i1,j),~,~] = predictor(OffspringDec(i1,:),Model{j});
                OffspringObj = ModelPrediction(trial, Model, problem);
            end
 end
    OffspringObj(:,1)=sum(trial,2)/length(label);    
     U_F =  OffspringObj;
     
%        for i2 = 1:size(trial,1)
%             trial = ArrrayDenormalization(trial, problem.lower, problem.upper);
%             y = zeros(size(trial,1),1);
%             for i6 = 1 : 1 
%                if Model1{1,i6} == 1
%                     for j = 1 : size(trial,1)
%                     [y(j,i6),~,~] = predictor(trial(j,:), Model1{2,i6});
%                     end
%                else
%                y(:,i6) = cal_via_net(trial, Model1{2,i6});
%                end
%          end
%                 
%        end         
    U_C=Calcv(trial,Cons);         
%     U_C=y;
%      [U_C,~] = RBFInterp(trial , para_con,0);
    
    U_FCV1 = [U_F,U_C];
    
    temp = trial;
    objFtemp = U_FCV1(:,1:2);
%     objFtemp = U_FCV1(:,1:2);
    temp_V1 = max(0,U_FCV1(:,3:end));
    conVtemp = sum(temp_V1,2);
    [trial, objFtrial, conVtrial]=preSelect_3(temp,objFtemp,conVtemp);
    
    
    offspring = trial;
    temp_F = objFtrial;
    temp_C = ones(popsize,m);
    temp_V = ones(popsize,m);
    temp_cV = conVtrial;%sum(temp_V,2);
    Off.D = offspring;
    Off.F = temp_F;
    Off.C = temp_C;
    Off.V = temp_V;
    Off.cV = temp_cV;
    
    % for A2
    Off2.D = temp;
    Off2.F = objFtemp;
    Off2.C = U_FCV1(:,2:end);
    Off2.V = temp_V1;
    Off2.cV = conVtemp;
    
% [~, unique_rows, ~] = unique(Off.D, 'rows');
% M1 = Off.D(unique_rows, :);
% M1_Off_F = Off.F(unique_rows,:);
% M1_Off_cV = Off.cV(unique_rows,:);
% 
% [~, unique_trial_rows, ~] = unique(temp, 'rows');
% [~, unique_indices] = ismember(temp(unique_trial_rows, :), M1, 'rows');
% unique_indices = unique_indices(unique_indices ~= 0);
% M2_indices = unique_trial_rows(~ismember(unique_trial_rows, unique_indices));
% 
% % 根据conVtemp的最小值对M2_indices进行排序
% [~, sort_indices] = sort(conVtemp(M2_indices));
% M2_indices = M2_indices(sort_indices);
% 
% M2_indices = M2_indices(1:min(300 - size(M1, 1), numel(M2_indices)));
% M2 = temp(M2_indices, :);
% 
% Off.D = [M1; M2];
% Off.F = [M1_Off_F; conVtemp(M2_indices)];
% Off.cV = [M1_Off_cV; conVtemp(M2_indices)];

% 合并A1.D和Off.D
combined_D = [A1.D; Off.D];

% 合并A1.F、A1.C、Off.F和Off.C
combined_F = [A1.F; Off.F];
combined_C = [A1.C; Off.C];
combined_cV = [A1.cV; Off.cV];
% 去重并保留相应的行
[~, unique_indices] = unique(combined_D, 'rows');
combined_D_unique = combined_D(unique_indices, :);
combined_F_unique = combined_F(unique_indices, :);
combined_C_unique = combined_C(unique_indices, :);
combined_cV_unique = combined_cV(unique_indices, :);

% 确保A1.D中原本属于A1.D的行保留在A1.D中
original_A1D_indices = ismember(combined_D_unique, A1.D, 'rows');
A1D_indices = find(original_A1D_indices);
A1_D_filled = combined_D_unique(A1D_indices, :);
A1_F_filled = combined_F_unique(A1D_indices, :);
A1_C_filled = combined_C_unique(A1D_indices, :);
A1_cV_filled = combined_cV_unique(A1D_indices, :);
% 确定需要填充的行数
remaining_rows = 150 - size(A1_D_filled, 1);

if remaining_rows > 0
    % 选择原来属于Off.C的行
    original_OffC_indices = ismember(combined_D_unique, Off.D, 'rows');
    fill_indices = find(original_OffC_indices);
    fill_D = combined_D_unique(fill_indices, :);
    fill_F = combined_F_unique(fill_indices, :);
    fill_C = combined_C_unique(fill_indices, :);
    fill_cV = combined_cV_unique(fill_indices, :);
    % 选择remaining_rows个具有最小fill_C值的行进行填充
    [~, sorted_indices] = sort(fill_cV);
    fill_indices = sorted_indices(1:remaining_rows);
    fill_D1 = fill_D(fill_indices, :);
    fill_F1 = fill_F(fill_indices, :);
    fill_C1 = fill_C(fill_indices, :);
    fill_cV1 = fill_cV(fill_indices, :);
    % 填充到A1.D、A1.F和A1.C中
    A1.D = [A1_D_filled; fill_D1];
    A1.F = [A1_F_filled; fill_F1];
    A1.C = [A1_C_filled; fill_C1];
    A1.cV = [A1_cV_filled; fill_cV1];
end

% 最终结果保存在A1.D_filled、A1.F_filled和A1.C_filled中

%     [A1.D,A1.F,A1.cV]=epsSelect(A1.D,A1.F,A1.cV,Off.D,Off.F,Off.cV,VAR); 
    [A12.D, FrontNo, CrowdDis] = EnvironmentalSelectionMOP(unique([Off.D;A1.D],'rows','stable'), N,Cons,label,VAR,subnetwork_genes,subnetwork_adjacency,CC);
[~, idxA12, ~] = intersect(A12.D, [ A1.D;Off.D], 'rows');
AAAA.F=[A1.F;Off.F];
A12.F =AAAA.F(idxA12,:);
AAAA.cV=[A1.cV;Off.cV];
A12.cV =AAAA.cV(idxA12,:);
AAAA.C=[A1.C;Off.C];
A12.C =AAAA.C(idxA12,:);
    A1=A12;
    
     if w ==  ceil(wmax/2)
        Half = A1;
    end
    
    w = w+1;

end
end

function Offspring = BinaryCrossover(Parent1,Parent2)
% Uniform crossover
k = rand(size(Parent1)) < 0.5;
Offspring1 = Parent1;
Offspring2 = Parent2;
Offspring1(k) = Parent2(k);
Offspring2(k) = Parent1(k);
Offspring = [Offspring1;Offspring2];
end
 function Offspring = BinaryCrossover1(Parent1,Parent2)
% Uniform crossover
k = rand(size(Parent1)) < 0.5;
Offspring1 = Parent1;
Offspring2 = Parent2;
Offspring1(k) = Parent2(k);
Offspring = Offspring1;
end
function Offspring = BinaryMutation(Offspring)
% Bitwise mutation
 Site = rand(size(Offspring)) < 10/size(Offspring,2);
% Site = rand(size(Offspring)) < 0.01;
Offspring(Site) = ~Offspring(Site);
end
function [FrontNo,MaxFNo] = NDSort(Pop,M,N,Cons,label,VAR,subnetwork_genes,subnetwork_adjacency,CC)
nsort  = N;
PopObj=Calobj(Pop,label,subnetwork_genes,subnetwork_adjacency,CC);
PopCon=Calcv(Pop,Cons);
Infeasible = PopCon>VAR;
PopObj(Infeasible,:) =repmat(max(PopObj,[],1),sum(Infeasible),1) +...
    repmat(sum(max(0,PopCon(Infeasible,:)),2),1,M);
[FrontNo,MaxFNo] = ENS_SS(PopObj,nsort);
end
