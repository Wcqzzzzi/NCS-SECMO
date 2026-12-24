function varargout = NCS_SECMO_Problem(action, varargin)
% NCS_SECMO_PROBLEM  NCS-SECMO 的独立约束三目标问题构建入口。
%
% 本文件包含 Main.m 中的数据映射、网络构建、目标、约束及其传递依赖。
% 不运行进化算法、代理模型、环境选择或加点策略；不会修改原始代码/数据。
% Greedy/OBP/MCMC 仍需要 Optimization Toolbox 和同目录 private 中的
% matching_mex.<mexext>；从原始表达数据构网还需要 normcdf。
%
% 直接运行一个九节点人工示例（不是患者数据）：
%   [problem, example] = NCS_SECMO_Problem();
%   [F,CV,detail] = problem.evaluate(example.X);
%   save('my_problem.mat','problem');
%
% 已在内存中的真实数据：
%   d.subnetwork_adjacency = A;      % Calobj 使用的动力学邻接矩阵
%   d.subnetwork_genes = genes;      % 与 A 行/列顺序一致，唯一基因名
%   d.label = label;                 % 同顺序的 0/1 先验药物靶点标签
%   d.CC = target_indices;           % 输出目标节点索引，不是先验药物靶点
%   d.z = z;                        % Main.m 的有向 [source,target,1] 边表
%   d.x0 = x0; d.y_f = y_f;          % 同节点顺序的肿瘤/期望正常状态
%   p = NCS_SECMO_Problem('build',d,struct('Seed',11,'SubspaceIndex',1));
%
% 从 Main.m 的原始文件构建（请换成自己的文件路径）：
%   d = struct();
%   d.NetworkFile = 'sample_result_1.mat';
%   d.LabelFile = 'BRCA1.mat';                   % 变量 m（或 label）
%   d.TargetFile = 'DE_BRCA_sample_result_1.mat'; % label,subnetwork_genes
%   d.InteractionFile = 'GIN_network_information.mat'; % reliable_interactions
%   d.NormalExpressionFile = 'BRCA_normal_yf.txt'; % 第1列基因、第2列数值
%   d.TumorExpressionFile = 'BRCA_tumor_x0.txt';
%   p = NCS_SECMO_Problem('build',d);
%   [F,CV,detail] = NCS_SECMO_Problem('evaluate',p,X);
%
% 其他公开入口：
%   manifest = NCS_SECMO_Problem('inventory');  % 原文件、作用及保留方式
%   F = NCS_SECMO_Problem('objectives',p,X);
%   [CV,g] = NCS_SECMO_Problem('constraints',p,X); % g<=0 可行
%   net = NCS_SECMO_Problem('pgin',raw); % raw 字段见 construct_pgin 注释
%
% 问题定义（列顺序与原 Calobj/NCS_SECMO_EA 完全一致，均最小化）：
%   x in {0,1}^D, B=diag(x), A=subnetwork_adjacency,
%   C=diag(ismember(1:D,CC)), dx/dt=A*x_state+B*u, y=C*x_state.
%   F(:,1)=sum(x)/D; F(:,2)=J(x); F(:,3)=1-x*label/D.
%   J=0.5*integral ||u_star(t)||^2 dt，t0=0,tf=1,100点梯形积分。
%   Cons=All_Check_B{SubspaceIndex}(CC,:), Cons*x'>=1。
%   CV=sum(Cons*x'<1)：未覆盖输出目标的个数，不是缺口之和。
%   X 中 >0.5 的元素取1，其余取0；保留 Calobj/Calcv 的阈值规则。
%
% 对应原始输出可控性条件为 rank([C*B,C*A*B,...,C*A^(D-1)*B])
% =numel(CC)。本代码按 Main.m 实际优化的一个 TCOA 子空间构建 Cons；
% 不把单个子空间宣称为给定数值 A 的全部秩约束可行域。
% z 来自可靠相互作用表，A 来自个体网络；这两种输入不自动互相替代。
% 默认子空间1与 Main.m 的 for j=1 一致；Seed=11使约束生成可复现。
% Seed=[] 时使用并推进调用者当前随机数流；指定种子时结束后恢复原流。
% Main.m 的尾部节点截断保留，记录在 p.mapping；缺失/重复表达基因报错，
% 不再悄悄跳过而导致状态向量错位。动力学矩阵按最大绝对行和归一化；
% 已归一化矩阵（含尾部裁剪）保持原值。其余能量和 CV 公式保持原样。
%
% 下方“原始函数汇编”包含完整的目标/约束计算链；源文件清单、差异和
% 第三方匹配程序来源另见同目录 问题构建清单.txt/source_manifest.json。

if nargin == 0
    action = 'demo';
end
if isstruct(action)
    varargin = [{action},varargin];
    action = 'build';
end
switch lower(char(action))
    case 'inventory'
        varargout{1} = problem_inventory();
    case 'demo'
        [p,ex] = problem_demo();
        varargout{1} = p;
        if nargout > 1, varargout{2} = ex; end
    case 'build'
        assert(~isempty(varargin),'NCS:Input','请提供数据结构 d。');
        options = struct();
        if numel(varargin)>1, options = varargin{2}; end
        varargout{1} = construct_problem(varargin{1},options);
    case 'pgin'
        varargout{1} = construct_pgin(varargin{1});
    case 'evaluate'
        p = varargin{1}; X = validate_population(varargin{2},p.D);
        F = evaluate_objectives(p,X);
        [CV,g] = evaluate_constraints(p,X);
        varargout{1} = F;
        if nargout>1, varargout{2} = CV; end
        if nargout>2
            varargout{3} = struct('X',double(X>0.5),'g',g,...
                'coverage',double(X>0.5)*p.Cons','feasible',CV==0,...
                'objective_names',{p.objective_names});
        end
    case 'objectives'
        p = varargin{1}; X = validate_population(varargin{2},p.D);
        varargout{1} = evaluate_objectives(p,X);
    case 'constraints'
        p = varargin{1}; X = validate_population(varargin{2},p.D);
        [varargout{1},g] = evaluate_constraints(p,X);
        if nargout>1, varargout{2} = g; end
    otherwise
        error('NCS:Action','未知入口：%s。请使用 build/evaluate/objectives/constraints/pgin/inventory/demo。',char(action));
end
end

function p = construct_problem(d,opts)
assert(isstruct(d) && isscalar(d),'NCS:Input','d 必须为标量结构。');
assert(isstruct(opts) && isscalar(opts),'NCS:Options','选项必须为标量结构。');
allowed = {'Seed','SubspaceIndex','AllowLegacyTrailingTrim'};
assert(all(ismember(fieldnames(opts),allowed)),'NCS:Options','存在未识别的选项。');
if ~isfield(opts,'Seed'), opts.Seed = 11; end
if ~isfield(opts,'SubspaceIndex'), opts.SubspaceIndex = 1; end
if ~isfield(opts,'AllowLegacyTrailingTrim'), opts.AllowLegacyTrailingTrim = true; end
validateattributes(opts.SubspaceIndex,{'numeric'},{'scalar','integer','positive'});
validateattributes(opts.AllowLegacyTrailingTrim,{'logical','numeric'},{'scalar','binary'});
if ~isempty(opts.Seed)
    validateattributes(opts.Seed,{'numeric'},{'scalar','integer','nonnegative','<=',2^32-1});
end
if isfield(d,'NetworkFile')
    net = load(d.NetworkFile,'subnetwork_adjacency','subnetwork_genes');
    d.subnetwork_adjacency = net.subnetwork_adjacency;
    d.subnetwork_genes = net.subnetwork_genes;
end
require_fields(d,{'subnetwork_adjacency','subnetwork_genes'});
A = d.subnetwork_adjacency;
validateattributes(A,{'numeric'},{'2d','square','real','finite','nonempty'});
A = double(full(A)); n = size(A,1);
genes = normalize_genes(d.subnetwork_genes,'subnetwork_genes');
assert(numel(genes)==n && numel(unique(genes))==n,'NCS:Genes','基因名须唯一且与邻接矩阵维度一致。');
if isfield(d,'LabelFile')
    labels = load(d.LabelFile);
    if isfield(labels,'m'), d.label=labels.m; else, d.label=labels.label; end
end
require_fields(d,{'label'});
validateattributes(d.label,{'numeric','logical'},{'vector','numel',n,'binary','finite'});
label = double(d.label(:));

% Main.m 的差异网络标签 -> 目标基因 -> 当前网络索引的同名映射。
if isfield(d,'TargetFile')
    targets = load(d.TargetFile,'label','subnetwork_genes');
    tg = normalize_genes(targets.subnetwork_genes,'TargetFile.subnetwork_genes');
    assert(numel(targets.label)==numel(tg),'NCS:Targets','目标文件标签长度与基因列表不符。');
    d.TargetGenes = tg(targets.label(:)~=0);
end
missingTargets = {};
if isfield(d,'TargetGenes')
    tg = normalize_genes(d.TargetGenes,'TargetGenes');
    [found,idx] = ismember(tg,genes);
    missingTargets = tg(~found);
    CC = idx(found);
else
    require_fields(d,{'CC'}); CC = d.CC(:);
end
validateattributes(CC,{'numeric'},{'vector','integer','positive','<=',n,'nonempty'});
assert(numel(unique(CC))==numel(CC),'NCS:Targets','CC/TargetGenes 中不能重复目标。');
CC = double(CC(:));

% 与 Main.m 一样，仅保留两端都能映射的可靠相互作用，且不自动补反向边。
if isfield(d,'InteractionFile')
    s = load(d.InteractionFile,'reliable_interactions');
    d.reliable_interactions = s.reliable_interactions;
end
unmappedInteractions = 0;
if isfield(d,'z')
    z = d.z;
else
    require_fields(d,{'reliable_interactions'});
    pairs = d.reliable_interactions;
    if istable(pairs), pairs=table2cell(pairs); end
    assert(size(pairs,2)>=2,'NCS:Edges','reliable_interactions 至少应有两列基因名。');
    left = normalize_genes(pairs(:,1),'reliable_interactions(:,1)');
    right = normalize_genes(pairs(:,2),'reliable_interactions(:,2)');
    [ok1,idx1] = ismember(left,genes); [ok2,idx2] = ismember(right,genes);
    keep=ok1 & ok2; unmappedInteractions=sum(~keep);
    z=[idx1(keep),idx2(keep),ones(sum(keep),1)];
end
validateattributes(z,{'numeric'},{'2d','real','finite','nonempty'});
assert(size(z,2)==2 || size(z,2)==3,'NCS:Edges','z 应为两列或 [source,target,1] 三列。');
if size(z,2)==2, z(:,3)=1; end
validateattributes(z(:,1:2),{'numeric'},{'integer','positive','<=',n});
assert(all(z(:,3)==1),'NCS:Edges','原 Main.m 的 z 第三列必须为1，不能传入边权。边权保留在 A 中。');
z=double(z);
assert(size(z,1)>=3,'NCS:LegacyGraph','原 Greedy 代码要求至少3行边；本汇编不替换其拓扑算法。');
graphN=max(max(z(:,1:2)));
if opts.AllowLegacyTrailingTrim
    assert(all(CC<=graphN),'NCS:LegacyGraph','输出目标超出原 Greedy 按边表推断的节点范围。');
end
% Targets without incoming edges remain valid: the original Markov wrapper
% explicitly adds check_B(C,C)=1, allowing direct actuation of those targets.
% Requiring EVERY target to have an incoming edge incorrectly rejects these.
assert(any(ismember(CC,z(:,2))),'NCS:LegacyGraph','所有目标均无入边，原 Greedy 的首层匹配为空。');
if graphN<n && opts.AllowLegacyTrailingTrim
    assert(~any(find(label) > graphN),'NCS:Trim','待截断的尾部含先验节点；原辅助整数规划可能错位，请先对齐全部输入。');
end

% 在截断前对完整网络严格对齐表达，不让缺失/重复基因悄悄改变向量顺序。
if isfield(d,'NormalExpressionFile')
    y_f=align_expression(d.NormalExpressionFile,genes,'正常期望状态');
elseif isfield(d,'y_f')
    y_f=d.y_f(:);
    if numel(y_f)==numel(CC) && numel(y_f)~=n
        padded=zeros(n,1); padded(CC)=y_f; y_f=padded;
    end
else
    error('NCS:States','请提供 y_f 或 NormalExpressionFile。');
end
if isfield(d,'TumorExpressionFile')
    x0=align_expression(d.TumorExpressionFile,genes,'肿瘤初始状态');
else
    require_fields(d,{'x0'}); x0=d.x0(:);
end
validateattributes(y_f,{'numeric'},{'vector','numel',n,'real','finite'});
validateattributes(x0,{'numeric'},{'vector','numel',n,'real','finite'});

assert(exist('intlinprog','file')~=0,'NCS:Dependency','生成约束需要 Optimization Toolbox 的 intlinprog。');
mexfile=fullfile(fileparts(mfilename('fullpath')),'private',['matching_mex.',mexext]);
assert(exist(mexfile,'file')~=0,'NCS:Dependency','缺少配套匹配程序：%s',mexfile);
BB=find(label~=0);
if ~isempty(opts.Seed)
    previous=rng; restore=onCleanup(@()rng(previous)); %#ok<NASGU>
    rng(opts.Seed,'twister');
end
if opts.AllowLegacyTrailingTrim
    constructionLog=evalc('[All_Check_B,driver_result]=Greedy_OBP_MCMC(z,BB,CC);');
else
    % The matrix explicitly defines the complete node universe. Isolated
    % trailing nodes require no invented edges and must not lose prior labels.
    constructionLog=evalc('[All_Check_B,driver_result]=Greedy_OBP_MCMC(z,BB,CC,n);');
    graphN=n;
end
assert(opts.SubspaceIndex<=numel(All_Check_B),'NCS:Subspace','SubspaceIndex 超过实际生成的 %d 个子空间。',numel(All_Check_B));
Cons=All_Check_B{opts.SubspaceIndex}(CC,:);
D=size(Cons,2);
assert(D<=n && D==graphN,'NCS:Dimensions','生成的约束列数与原边表的节点数不一致。');
kept=(1:D)'; trimmed=(D+1:n)';
A=A(kept,kept); label=label(kept); genes=genes(kept);
[A,network_normalization]=normalize_network_matrix(A,'if_needed');
x0=double(x0(kept)); y_f=double(y_f(kept));
assert(all(sum(Cons,2)>=1),'NCS:Constraints','存在无法覆盖的目标行。');

p=struct('M',3,'D',D,'lower',zeros(1,D),'upper',ones(1,D),...
    'intcon',1:D,'encoding','binary','minimize',true(1,3),...
    'objective_names',{{'driver_fraction','control_energy','prior_target_loss'}},...
    'label',label,'Cons',Cons,'subnetwork_genes',{genes},...
    'subnetwork_adjacency',A,'CC',CC,'BB',BB,'z',z,...
    'x0',x0,'y_f',y_f,'t0',0,'tf',1,'num_points',100,...
    'All_Check_B',{All_Check_B},'driver_result',{driver_result},...
    'SubspaceIndex',opts.SubspaceIndex,'Seed',opts.Seed,...
    'nConstraints',size(Cons,1),'Aineq',-Cons,'bineq',-ones(size(Cons,1),1),...
    'constructionLog',constructionLog,'network_normalization',network_normalization);
p.C=zeros(D); p.C(sub2ind([D D],CC,CC))=1;
p.mapping=struct('original_node_count',n,'retained_indices',kept,...
    'trimmed_indices',trimmed,'unmapped_target_genes',{missingTargets},...
    'unmapped_interactions',unmappedInteractions);
% 句柄捕获未含句柄的结构，避免自引用；可单独保存并重新装载。
core=p;
p.Calobj=@(X)NCS_SECMO_Problem('objectives',core,X);
p.Calcv=@(X)NCS_SECMO_Problem('constraints',core,X);
p.evaluate=@(X)NCS_SECMO_Problem('evaluate',core,X);
end

function F=evaluate_objectives(p,X)
if isempty(X), F=zeros(0,3); return; end
normalData=table(p.subnetwork_genes,p.y_f,'VariableNames',{'gene','value'});
tumorData=table(p.subnetwork_genes,p.x0,'VariableNames',{'gene','value'});
F=Calobj(X,p.label,p.Cons,p.subnetwork_genes,p.subnetwork_adjacency,p.CC,...
    normalData,tumorData);
end

function [CV,g]=evaluate_constraints(p,X)
CV=Calcv(X,p.Cons);
g=1-double(X>0.5)*p.Cons';
end

function X=validate_population(X,D)
assert((isnumeric(X)||islogical(X)) && isreal(X) && all(isfinite(X(:))),...
    'NCS:Population','X 必须为有限实数或逻辑矩阵。');
if isvector(X) && numel(X)==D && size(X,2)~=D, X=X'; end
assert(ismatrix(X) && size(X,2)==D,'NCS:Population','X 的每行是一个解，列数必须为 D=%d。',D);
X=double(X);
end

function v=align_expression(source,genes,label)
if istable(source), t=source; else, t=readtable(source); end
assert(width(t)>=2,'NCS:Expression','%s文件至少有两列。',label);
names=normalize_genes(t{:,1},label);
values=t{:,2};
assert(isnumeric(values) && isvector(values),'NCS:Expression','%s第2列必须为数值。',label);
[found,idx]=ismember(genes,names);
if ~all(found)
    missing=genes(~found); error('NCS:MissingExpression','%s缺少基因：%s',label,strjoin(missing(1:min(8,end)),', '));
end
for i=1:numel(genes)
    assert(sum(strcmp(names,genes{i}))==1,'NCS:DuplicateExpression','%s中基因 %s 重复，不能唯一对齐。',label,genes{i});
end
v=values(idx); v=v(:);
end

function genes=normalize_genes(names,label)
if isstring(names), names=cellstr(names(:)); end
if ischar(names), names=cellstr(names); end
assert(iscell(names) && isvector(names) && all(cellfun(@ischar,names(:))),...
    'NCS:GeneNames','%s 必须为基因名的 cellstr/string 向量。',label);
genes=names(:);
assert(all(~cellfun(@isempty,genes)),'NCS:GeneNames','%s 不能含空基因名。',label);
end

function require_fields(s,names)
missing=names(~isfield(s,names));
assert(isempty(missing),'NCS:Input','缺少输入字段：%s',strjoin(missing,', '));
end

function net=construct_pgin(raw)
% 原 MainNetworkConstruction.m 的单患者网络构建部分。
% raw.tumor_sample, raw.normal_sample: G x 1，相同基因顺序；
% raw.normal_reference: G x N，正常参考矩阵；raw.gene_names: G个基因名；
% raw.New_A: G x G 原程序的相互作用掩码（不能遗漏/自动生成）。
% 原始文件的解压、患者循环、存盘是I/O，不参与优化问题定义。
require_fields(raw,{'tumor_sample','normal_sample','normal_reference','gene_names','New_A'});
genes=normalize_genes(raw.gene_names,'raw.gene_names'); G=numel(genes);
validateattributes(raw.tumor_sample,{'numeric'},{'column','numel',G,'real','finite'});
validateattributes(raw.normal_sample,{'numeric'},{'column','numel',G,'real','finite'});
validateattributes(raw.normal_reference,{'numeric'},{'2d','real','finite','nrows',G});
assert(size(raw.normal_reference,2)>2,'NCS:Reference','正常参考样本至少3列。');
validateattributes(raw.New_A,{'numeric','logical'},{'size',[G G],'real','finite'});
assert(exist('normcdf','file')~=0,'NCS:Dependency','SSN 构网需要 normcdf。');
[R0,P]=SSN(raw.tumor_sample,raw.normal_reference);
P(isnan(P))=0; P(abs(P)>=0.05)=0; P(P~=0)=1;
[R1,P1]=SSN(raw.normal_sample,raw.normal_reference);
P1(isnan(P1))=0; P1(abs(P1)>=0.05)=0; P1(P1~=0)=1;
C=P-P1; R=abs(log2(abs(R0./R1))); R(isnan(R))=0;
D=abs(C).*R; CC=D.*raw.New_A; CC(isnan(CC))=0; CC(CC==inf)=0;
k=sum(CC); nodes=find(k~=0)';
A=CC(nodes,nodes); A(A~=0)=1;
rawA=A; [A,network_normalization]=normalize_network_matrix(A,'force');
net=struct('subnetwork_adjacency',A,'subnetwork_adjacency_raw',rawA, ...
    'network_normalization',network_normalization,'subnetwork_genes',{genes(nodes)},...
    'subnetwork_nodes',nodes,'scores',k(nodes)');
end

function [p,ex]=problem_demo()
% 人工九节点输入，完全包含在本文件中，不读取患者或 examples 下的数据。
edges=[1 2 .8;1 3 .6;2 3 1;3 4 .25;4 5 .7;4 6 .9;...
    5 6 .5;6 7 .3;7 8 .8;7 9 .6;8 9 1.1];
A=zeros(9);
for i=1:size(edges,1)
    A(edges(i,1),edges(i,2))=edges(i,3); A(edges(i,2),edges(i,1))=edges(i,3);
end
d=struct('subnetwork_adjacency',A,'subnetwork_genes',...
    {arrayfun(@(i)sprintf('v%d',i),(1:9)','UniformOutput',false)},...
    'label',[1;0;0;1;0;0;1;0;0],'CC',[2;5;8],...
    'z',[edges(:,1:2),ones(11,1);edges(:,[2 1]),ones(11,1)],...
    'x0',[1.6;2;1.2;1.3;1.8;1.1;1.5;2.2;1.4],...
    'y_f',[0;.4;0;0;.5;0;0;.3;0]);
p=construct_problem(d,struct('Seed',11,'SubspaceIndex',1));
X=zeros(4,9); X(1,[1 4 7])=1; X(2,[2 5 8])=1;
X(3,[1 2 4 5 7 8])=1; X(4,:)=1;
[F,CV,detail]=NCS_SECMO_Problem('evaluate',p,X);
ex=struct('description','v1-v9 人工示例，不是生物/临床实证数据',...
    'input',d,'X',X,'F',F,'CV',CV,'detail',detail);
fprintf('人工问题构建完成：D=%d，M=%d，子空间数=%d，当前子空间=%d。\n',...
    p.D,p.M,numel(p.All_Check_B),p.SubspaceIndex);
disp(array2table([F CV],'VariableNames',{'driver_fraction','energy','prior_loss','CV'}));
end

function t=problem_inventory()
rows={...
    'Main.m','数据映射和子空间选择','construct_problem：目标/可靠边映射、BB、CC、Cons、尾部截断';...
    'NCS_SECMO_EA.m (problem fields only)','变量域和目标维数','M=3,D=size(Cons,2),lower=0,upper=1，二进制';...
    'Code_construct_PGIN/MainNetworkConstruction.m','个体网络预处理','construct_pgin：保留单患者构网公式；解压、循环和存盘由调用者管理';...
    'Code_construct_PGIN/SSN.m','SSN相关性变化及显著性','SSN 原函数';...
    'Appendix/Calobj.m','三个最小化目标/控制能量','原公式、目标列序、100点积分；增加显式表达表参数';...
    'Appendix/Calcv.m','约束违反度','原函数：统计未覆盖的目标行数';...
    'Appendix/Greedy_OBP_MCMC.m','生成全部采样子空间','原函数：NM=1,num_max=1000,no_change_num_max=5,c=10';...
    'Appendix/Markov_chain_driver.m','初始匹配/OBP/链权重','原函数';...
    'Appendix/New_Markov_chain_driver.m','更新Markov链','增加单层链返回原链的退化保护，其余原样';...
    'Appendix/check_Greedy.m','迭代二部图最大匹配','原函数';...
    'Appendix/check_re_Greedy.m','更新匹配及后续层','原函数';...
    'Appendix/check_Markov_sampling.m','匹配边替换采样','原函数';...
    'Appendix/check_subspace.m','目标可控子空间矩阵','原函数';...
    'Appendix/check_IIP2.m','OBP辅助二进制规划','原函数：intlinprog，2*驱动数-先验驱动数';...
    'Appendix/find_driver.m','识别链中未匹配驱动节点','原函数（仅补函数end）';...
    'Appendix/matching.m','最大基数匹配接口','原函数；依赖第三方matching_mex';...
    'Appendix/private/get_matlab_bgl_options.m','匹配接口选项','原函数（仅补函数end）';...
    'Appendix/private/check_matlab_bgl.m','匹配图合法性检查','原函数（仅补函数end）';...
    'Appendix/private/merge_options.m','合并匹配选项','原函数（仅补函数end）';...
    'Appendix/private/merge_structs.m','合并选项结构','原函数（仅补函数end）';...
    'Appendix/set_matlab_bgl_default.m','默认匹配选项','原函数';...
    'Appendix/private/matching_mex.mexw64','最大基数匹配计算内核','二进制原样复制到private，保留MatlabBGL版权来源'};
t=cell2table(rows,'VariableNames',{'Source','Role','IncludedAs'});
end

% ======================== 原始函数汇编 ========================

% ---- 来源：normalize_network_matrix.m ----
function [normalized, info] = normalize_network_matrix(A, mode)
% Normalize dynamics by the maximum absolute row sum, without changing support.
% 'force' applies A/dmax exactly; 'if_needed' preserves already-bounded inputs,
% including pre-normalized matrices after a trailing-node crop.
if nargin<2, mode='force'; end
validateattributes(A,{'numeric','logical'},{'2d','square','real','finite','nonempty'});
assert(ismember(string(mode),["force","if_needed"]),'NCS:NormalizationMode','Unknown normalization mode.');
A=double(A); dmax=full(max(sum(abs(A),2))); scale=dmax;
if scale==0, scale=1; end
if strcmp(mode,'if_needed') && dmax<=1+1e-12, scale=1; end
normalized=A/scale;
bound=full(max(sum(abs(normalized),2)));
assert(bound<=1+1e-12,'NCS:NormalizationBound','Normalized row norm exceeds one.');
info=struct('method','max_abs_row_sum','scale',scale,'input_max_abs_row_sum',dmax, ...
    'output_max_abs_row_sum',bound,'applied',scale~=1, ...
    'spectral_radius_upper_bound',bound,'continuous_time_asymptotic_stability_claimed',false);
end

% ---- 来源：NCS_ControlEnergy.m ----
function varargout=NCS_ControlEnergy(action,varargin)
% One finite-horizon energy implementation for ALL solvers and cancer cohorts.
% C*exp(A*t) is formed by a converged exponential-action series, NOT V*exp(D)*V'.
switch lower(action)
    case 'prepare'
        A=varargin{1}; CC=varargin{2}(:); x0=varargin{3}(:); yf=varargin{4}(:);
        opts=struct(); if numel(varargin)>4, opts=varargin{5}; end
        if ~isfield(opts,'T'), opts.T=1; end
        if ~isfield(opts,'GridPoints'), opts.GridPoints=100; end
        if ~isfield(opts,'ExponentialTolerance'), opts.ExponentialTolerance=1e-13; end
        if ~isfield(opts,'ReachabilityTolerance'), opts.ReachabilityTolerance=1e-7; end
        validateattributes(opts.T,{'numeric'},{'scalar','positive','finite'});
        validateattributes(opts.GridPoints,{'numeric'},{'scalar','integer','>=',2});
        [A,normalization]=normalize_network_matrix(A,'if_needed');
        n=size(A,1); m=numel(CC);
        assert(numel(x0)==n && (numel(yf)==n || numel(yf)==m),'NCS:States','State dimensions do not match the patient.');
        if numel(yf)==n, yf=yf(CC); end
        assert(all(isfinite(x0)) && all(isfinite(yf)),'NCS:States','Nonfinite states.');
        C=sparse(1:m,CC,1,m,n); tau=linspace(0,opts.T,opts.GridPoints);
        weights=ones(opts.GridPoints,1)*opts.T/(opts.GridPoints-1); weights([1 end])=weights([1 end])/2;
        propagators=zeros(m,n,opts.GridPoints); A=sparse(A);
        for k=1:opts.GridPoints
            propagators(:,:,k)=exponential_action(A',full(C'),opts.T-tau(k),opts.ExponentialTolerance)';
        end
        context=struct('A',A,'CC',CC,'x0',x0,'yf',yf,'C',C, ...
            'Phi',propagators,'weights',weights,'tau',tau,'options',opts,'normalization',normalization, ...
            'delta',yf-propagators(:,:,1)*x0,'D',n);
        varargout{1}=context;
    case 'evaluate'
        context=varargin{1}; X=double(varargin{2}>0.5); count=size(X,1); m=numel(context.CC);
        assert(size(X,2)==context.D,'NCS:Population','Decision dimension mismatch.');
        energy=zeros(count,1); residual=zeros(count,1); reciprocalCondition=zeros(count,1);
        for i=1:count
            selected=find(X(i,:)); G=zeros(m);
            for k=1:numel(context.tau)
                E=context.Phi(:,selected,k);
                G=G+context.weights(k)*(E*E');
            end
            G=(G+G')/2; q=pinv(G)*context.delta;
            residual(i)=norm(G*q-context.delta)/max(1,norm(context.delta));
            reciprocalCondition(i)=rcond(G);
            if residual(i)>context.options.ReachabilityTolerance
                energy(i)=Inf;
            else
                % Equivalent to trapezoidal integration of 0.5*||u*(t)||^2
                % with this SAME quadrature Gramian (also valid for singular,
                % reachable output systems).
                energy(i)=max(0,real(0.5*q'*G*q));
            end
        end
        varargout{1}=energy;
        if nargout>1
            varargout{2}=struct('relative_terminal_residual',residual, ...
                'gramian_rcond',reciprocalCondition,'valid',isfinite(energy));
        end
    otherwise
        error('NCS:EnergyAction','Unknown energy action.');
end
end

function result=exponential_action(A,B,t,tolerance)
% Remainder bound ||B||_1*exp(a)*a^(k+1)/(k+1)!, a=|t|*||A||_1.
% This converges quickly after max-row-sum normalization, including directed A.
result=B; term=B; a=abs(t)*norm(A,1); remainder=norm(B,1)*exp(a); power=1;
if a==0, return; end
for k=1:256
    term=(t/k)*(A*term); result=result+term;
    power=power*a/k;
    if remainder*power*a/(k+1)<=tolerance*max(1,norm(result,1)), return; end
end
error('NCS:ExponentialConvergence','Matrix exponential action did not meet its tolerance.');
end

% ---- 来源：Appendix/Calobj.m ----
function [f,detail]=Calobj(pop,label,Cons,subnetwork_genes,A,CC,normalData,tumorData,opts)
% Legacy objective order: [driver_fraction, control_energy, prior_target_loss].
% Patient states MUST be explicit. No hidden BRCA expression-file fallback.
assert(nargin>=8,'NCS:ExplicitStatesRequired', ...
    'Supply this patient''s normalData and tumorData, or use the paper experiment runner.');
if nargin<9, opts=struct(); end
if istable(normalData), yf=align_values(normalData,subnetwork_genes); else, yf=normalData(:); end
if istable(tumorData), x0=align_values(tumorData,subnetwork_genes); else, x0=tumorData(:); end
context=NCS_ControlEnergy('prepare',A,CC,x0,yf,opts);
X=double(pop>0.5); [energy,detail]=NCS_ControlEnergy('evaluate',context,X);
f=[sum(X,2)/numel(label),energy,1-X*double(label(:))/numel(label)];
end
function values=align_values(data,genes)
names=string(data{:,1}); assert(numel(unique(names))==numel(names),'NCS:ExpressionDuplicates','Duplicate expression genes.');
[ok,loc]=ismember(string(genes),names);
assert(all(ok),'NCS:MissingExpression','Expression file does not cover every network gene.');
values=double(data{loc,2});
end

% ---- 来源：Appendix/Calcv.m ----
function CV=Calcv(pop,Cons)
%% 函数值
pop(pop>0.5)=1;
pop(pop<=0.5)=0;
ind=pop';
cv=Cons*ind;
CV=sum(cv<1,1)';
end

% ---- 来源：Appendix/Greedy_OBP_MCMC.m ----
function [All_Check_B,driver_result] = Greedy_OBP_MCMC( z,BB,CC,N )
%FUNCTION:Find optioanl drivers to target control a system by minimizing the total number of driver nodes 
%and meantime maximizing the number of constrained nodes among those drivers. 
%Inputs:
%      network_fileName---The network structure consists the edges which nodes are connected.
%      constrained_nodes_fileName---A certain well-selected network nodes are expected that more driver nodes are consistent with.
%      targets_fileName-----A subset of nodes are expected to be controlled from any initial state to any desired state.
%Output:
%      driver_result----the optional driver nodes for target controlling complex networks in each Markov samplings.
%****************************load data***************************************

%****************************setting parameters***************************************
if nargin<4, N=max(max(z)); end
assert(N>=max(max(z(:,1:2))),'Node universe smaller than edge indices.');
B=[1:N]';
NM=1;%The number of candidate matches produced each time 
num_max=1000;%Random sampling num_max times, to observe the impact of indicators 
% c=5;%The parameter in Markov samplings
no_change_num_max=5;
c=10;
eff_mcmc_o=[];
i=1;j=1;    
C=CC;
B_fda=BB;
%******************************Greedy algorithm and OBP**************************

L=[];
[ check_B0,final_predict_driver0,omiga0,TK0,kexi1, kexi2, kexi3, kexi4 ,length_lower_bound] = Markov_chain_driver( z,B,B_fda,C,NM );
Kexi1(i,j)=kexi1;Kexi2(i,j)=kexi2;eff_Greedy_o(i,j)=(1-kexi1+kexi2)/2;
Kexi3(i,j)=kexi3;Kexi4(i,j)=kexi4;eff_OBP_o(i,j)=(1-kexi3+kexi4)/2;
Lower_bound(i,j)=length_lower_bound/length(C);

All_Check_B{1,1}=check_B0;
 %*******************************MCMC*******************************************
 Y=[];Y1=[];Y2=[];Y3=[];
Y(1,1)=omiga0;YY{1,1}=final_predict_driver0;
Y1(1,1)=kexi4;Y2(1,1)=kexi3;Y3(1,1)=(1-kexi3+kexi4)/2;
ind_max=1;num_iter=2;no_change_num=1;    
kk=2;
while ind_max
    
  % generate new Markov chain
  % Assume that the length of Markov chain(TK0) is k，randomly choose a
  % edge，replace it by a new edge，untill generate a new markov chaon

  [final_predict_driver1,omiga1,TK1] = New_Markov_chain_driver( z,B,B_fda,C,NM,TK0);
  [check_B1,CC] = check_subspace( TK1,B,N );

 for i_c=1:length(C)
     check_B1(C(i_c,1),C(i_c,1))=1;
 end
 All_Check_B{kk,1}=check_B1;
 kk=kk+1;
% monto carlo部分：
  %Monto carlo simulation：accept probability

  p=min(1,exp(c*(omiga1-omiga0)));
  r=rand;
  if r<=p
      Y1(num_iter,1)=max(sum(ismember(final_predict_driver1,B_fda))/length(final_predict_driver1));
      Y2(num_iter,1)=min(length(final_predict_driver1)/length(C));
      Y3(num_iter,1)=max((1-length(final_predict_driver1)/length(C)+sum(ismember(final_predict_driver1,B_fda))/length(final_predict_driver1))/2);
      Y(num_iter,1)=omiga1;
      
      TK0=TK1;

    
      omiga0=omiga1;
      final_predict_driver0=final_predict_driver1;
  end
  
  if r>p
      Y1(num_iter,1)=max(sum(ismember(final_predict_driver0,B_fda))/length(final_predict_driver0));
      Y2(num_iter,1)=min(length(final_predict_driver0)/length(C));
      Y3(num_iter,1)=max((1-length(final_predict_driver0)/length(C)+sum(ismember(final_predict_driver0,B_fda))/length(final_predict_driver0))/2);
      Y(num_iter,1)=omiga0;
%       YY{num_iter,1}=final_predict_driver0;
       TK0=TK0; 
       omiga0=omiga0;
       final_predict_driver0=final_predict_driver0;
       
  end
  
   %**************** **************

   if num_iter>2
   oniga_now=max(Y);
   oniga_pre=max(Y(1:num_iter-1,:));
   if oniga_pre==oniga_now
   no_change_num=no_change_num+1;
   end
   end
   

   YY{num_iter,1}=final_predict_driver0;
   num_iter=num_iter+1;
  
   if num_iter>num_max
      ind_max=0;
   end
   
   if no_change_num>no_change_num_max
      ind_max=0;
   end
  
end

if c==10
Kexi5_5(i,j)=min(Y2);Kexi6_5(i,j)=max(Y1);
eff_mcmc_5_o{i,j}=Y;
driver_5=YY;
end


%save the results

driver_result=driver_5;


end

% ---- 来源：Appendix/Markov_chain_driver.m ----
function [  check_B,final_predict_driver,omiga,TK,kexi1, kexi2, kexi3, kexi4,length_lower_bound ] = Markov_chain_driver( z,B,B_fda,C,NM )
%Function:obtain the Markov chain to obtain the driver set
%Input:z----network
%      B----all nodes
%      B_fda--constrained control nodes
%      C------targeted nodes
%      NM=1 Markov chain parameter
%Output：
%      final_predict_driver--predicted driver set
%      omiga----the weight of Markov chain
%      TK-------new Markov chain
 N=max(B);
 [TK,RR] = check_Greedy( z,C,NM );
 lower_bound=setdiff(RR{1,1},TK{1,1}(:,2));
 length_lower_bound=length(lower_bound);

 [driver_set] = find_driver( TK,RR );
 [check_B,CC] = check_subspace( TK,B,N );

 for i_c=1:length(C)
     check_B(C(i_c,1),C(i_c,1))=1;
 end
 
 
[dn,fraction,weight]=check_IIP2(B_fda,check_B,C); 


 kexi1=length(driver_set)/length(C);
 kexi2=sum(ismember(driver_set,B_fda))/length(driver_set);
 kexi3=length(dn)/length(C);
 kexi4=sum(ismember(dn,B_fda))/length(dn);
 
%find new potential driver nodes
all_dn=[];
inter_dn=dn;
all_fda_num=[];
predict_driver=dn;
b = unique ( predict_driver','rows');
 final_predict_driver=b';
omiga=sum(ismember(dn,B_fda))-2*length(dn);

   
end

% ---- 来源：Appendix/New_Markov_chain_driver.m ----
function  [final_predict_driver,omiga,TK] = New_Markov_chain_driver( z,B,B_fda,C,NM,TK0)
%%
%function:
%        Based on the previous Markov chain,obtain the new Markov chain
%        Note：choose v uniformly at random from Mt and choose w
%                 uniformly from the matched links to be replaced ,M(t+1)=M(t)-{v}+{w}          
%****************************************************************************************
%Input:
%      z----the connection list
%      B----ALL nodes in the network
%      B_fda--constrained control nodes(individual mutations)
%      C------targeted genes
%      NM=1，the default parameter in the Markov chain sampling
%      TK0----previous Markov chain
%****************************************************************************************
%Output：
%      final_predict_driver1------new driver set
%      omiga1----the weight of Markov chain
%      TK1-------the new Markov chain
%****************************************************************************************
[row_TK0,colunm_TK0]=size(TK0);

% Extraction guard: the original randperm loop cannot leave a one-layer chain.
% Keep that chain rather than hanging; multi-layer behavior is unchanged.
if row_TK0<=1
    TK=TK0;
    N=max(B);
    [check_B,~]=check_subspace(TK,B,N);
    [dn,~,~]=check_IIP2(B_fda,check_B,C);
    final_predict_driver=unique(dn(:));
    omiga=sum(ismember(dn,B_fda))-2*length(dn);
    return;
end

p1 = randperm(row_TK0)';

while p1(1) == 1
    p1 = randperm(row_TK0)'; % 重新随机排列
end

index=1;i=1;
while index
    k=p1(i,1)
   [TK,eva_index] = check_re_Greedy( z,C,NM,TK0,k);
      

if eva_index==0
    i=i+1;
end

if eva_index==1
    break;
end
    

if i>length(p1)
    break;
end

end

 N=max(B);
 [check_B,CC] = check_subspace( TK,B,N );
 
 
 [dn,fraction,weight]=check_IIP2(B_fda,check_B,C); 

dn=dn';;
% inter_dn=all_dn;
 predict_driver=dn;
b = unique ( predict_driver','rows');
 final_predict_driver=b';
% driver_set=predict_driver(:,1);
omiga=sum(ismember(dn,B_fda))-2*length(dn);

   
end

% ---- 来源：Appendix/check_Greedy.m ----
function [ TK,RR] = check_Greedy( z,C,NM )
%%
%Function:find the maximum matching in the linking and dyanmic graph
%Input:   z:the structure of network
%         C:target nodes
%         NM:the maximum iterted number
%Output:
%         TK:the maximum matching in the linking and dyanmic graph
TK=cell(NM,1);
R0=C;
N=max(max(z));
M=size(z);
T=M(1,1);
zz=zeros(N);
yy=[];
r=1;
for i=1:T
zz(z(i,2),z(i,1))=1;
end
g=zz;
KK=[];
MKK1=[];
Q=1;
CC=C;
r_repeat=1;
while Q
    
RR{r,1}=R0;    
  
%R0is the right target nides in the N step
m3=length(R0);
k=1;E=[];
for i=1:length(z)
    [x1,y1]=ismember(z(i,2),R0);
    if x1~=0
        E(k,:)=z(i,:);k=k+1;
    end    
end


%the stop condition

if sum(sum(E))==0
    Q=0;
end

if sum(sum(E))~=0
% *************find the maximum mathcing in each iterted bipartite graph***********************

Z=[];
N=length(g);
Z(:,1)=E(:,1);Z(:,2)=E(:,2)+N;
B=[];
[c,d]=size(Z);
for i=1:c
    B(Z(i,1),Z(i,2))=1;
    B(Z(i,2),Z(i,1))=1;
end
B=sparse(B);

F = matching(B);
f=[];
f(:,1)=[1:N]';
f(:,2)=F(1:N,1);
PP=[];kk=1;
for i=1:length(f)
    if f(i,2)~=0
        PP(kk,1)=f(i,1);PP(kk,2)=f(i,2)-N;
        kk=kk+1;
    end
end
M=zeros(N);
[oo1,oo2]=size(PP);
for i=1:oo1
    M(PP(i,1),PP(i,2))=1;
end


% [M,result] = Greedy_markov( F,CC,Z,E,g,N,NM );
   I=1;K=[];
    [a,b]=size(M);
for i=1:a
    [x,y]=find(M(i,:)~=0);
    if length(x)~=0
        K(I,1)=i; K(I,2)=y;
        I=I+1;
    end
end
Q=1;
m1=length(MKK1);
R0=K(:,1);
CC=E(:,1);


m4=length(R0);

TK{r,1}=K;

KK=[KK;K];
MKK=unique(KK,'rows');
MKK1=MKK;
r=r+1;
m2=length(MKK1);


if (m1==m2) && (m3==m4) 
    r_repeat=r_repeat+1;
else
    r_repeat=0;
end



if r_repeat>=50
Q=0;
end


end


end



 Mark=[];
for i=1:length(TK)
       
               if length(TK{i,1})==0
                   Mark(i,1)=1;
               end
               if length(TK{i,1})~=0
                   Mark(i,1)=0;
               end
 end
    [sv1,sg1]=find(Mark==1);
    
    
   TK(sv1)=[];


 RR=RR(1:length(TK));  
  
   
end

% ---- 来源：Appendix/check_re_Greedy.m ----
function [TK,eva_index] = check_re_Greedy( z,C,NM,TK0,k)
%%
%Function:randomly find new maximum matching in iterated bipartite graph
%Input:
%     TKO:maximum matching in linking and dynamic graph
%     z:the adjacency list 
%     C:targeted nodes
%     NM:The maximum iterated number
%     k:the address of generated new maximum matching
%Output:
%     TK:new maximum matching in linking and dynamic graph
%     eva_index:evaluate whether we find new maximum matching

TK(1:k,1)=TK0(1:k,1);
now_matching=TK0{k,1};
% randomly choose the address of the R0 to produce a new match

R0=now_matching(:,2);
% The first parameter: m

 m=now_matching;

 N=max(max(z));
 m(:,2)= m(:,2)+N;
 
 m=m(:,1:2);
% The second parameter:Z

 num=1;E=[];
for i=1:length(z)
    [x1,y1]=ismember(z(i,2),R0);
    if x1~=0
        E(num,:)=z(i,:);num=num+1;
    end    
end
Z=[];
Z(:,1)=E(:,1);Z(:,2)=E(:,2)+N;

%The third parameter:M
 M=zeros(N);
 PP=now_matching;
[row_P,colunm_P]=size(PP);
for i=1:row_P
    M(PP(i,1),PP(i,2))=1;
end
 
 % the main function of Markov chain
[ M_new,eva_index] = check_Markov_sampling( m,Z,M);



if eva_index==1
        
%**********************replace the late updated bipartite graph***************************   
    

 [H3,H4]=find(M_new~=0);
 R0=H3;
 match=[H3 H4];
TK{k,1}= match;

N=max(max(z));
M=size(z);
T=M(1,1);
zz=zeros(N);
yy=[];
r=1;
for i=1:T
zz(z(i,2),z(i,1))=1;
end
g=zz;
KK=[];
MKK1=[];
Q=1;
CC=C;

while Q
    
  %R0 is the right targeted nodes of the updated bipartite graph in the N step
%unmatched nodes in the N step

m3=length(R0);
kK=1;E=[];
for i=1:length(z)
    [x1,y1]=ismember(z(i,2),R0);
    if x1~=0
        E(kK,:)=z(i,:);kK=kK+1;
    end    
end


%迭代终止条件
if sum(sum(E))==0
    Q=0;
end

if sum(sum(E))~=0
% *************Use Hungary algorithm,to calculate the maximum matching ***********************
Z=[];
N=length(g);
Z(:,1)=E(:,1);Z(:,2)=E(:,2)+N;
B=[];
[c,d]=size(Z);
for i=1:c
    B(Z(i,1),Z(i,2))=1;
    B(Z(i,2),Z(i,1))=1;
end
B=sparse(B);

F = matching(B);

f=[];
f(:,1)=[1:N]';
f(:,2)=F(1:N,1);
PP=[];kk=1;
for i=1:length(f)
    if f(i,2)~=0
        PP(kk,1)=f(i,1);PP(kk,2)=f(i,2)-N;
        kk=kk+1;
    end
end
M=zeros(N);
[oo1,oo2]=size(PP);
for i=1:oo1
    M(PP(i,1),PP(i,2))=1;
end

   I=1;K=[];
    [a,b]=size(M);
for i=1:a
    [x,y]=find(M(i,:)~=0);
    if length(x)~=0
        K(I,1)=i; K(I,2)=y;
        I=I+1;
    end
end
Q=1;
m1=length(MKK1);
R0=K(:,1);

CC=E(:,1);


m4=length(R0);

TK{k+1,1}=K;

KK=[KK;K];
MKK=unique(KK,'rows');
MKK1=MKK;
k=k+1;

m2=length(MKK1);


if (m1==m2) && (m3==m4) 
    Q=0;
end

end


end



 Mark=[];
for i=1:length(TK)
       
               if length(TK{i,1})==0
                   Mark(i,1)=1;
               end
               if length(TK{i,1})~=0
                   Mark(i,1)=0;
               end
 end
    [sv1,sg1]=find(Mark==1);
    
    
   TK(sv1)=[];
   
end



if eva_index==0
    TK=[];
    
end

end

% ---- 来源：Appendix/check_Markov_sampling.m ----
function [ final_PP,eva_index] = check_Markov_sampling( m,Z,M)
%%Function: The process of Markov sampling
%Input：
%m:initial maximum matching connections
%Z:roginal connections between nodes
%M：original markov chain
%Output：
%M：different maximum matching in the markov sampling
%eva_index:the index denotes whether we suceessfully find the new maximum matching
%%
final_PP=[];
[row_m,colunm_m]=size(m);
 M_new=M;
M1=cell(row_m,1);M1{1,1}=M; 
eva_index=0;
Z1=[];
[row_Z,colunm_Z]=size(Z);
for t=1:row_Z
  
    Z1(t,1)=Z(t,1);Z1(t,2)=Z(t,2);
    [er1,et1]=ismember(Z(t,1),m(:,1));
    if et1~=0
    [er2,et2]=ismember(Z(t,2),m(et1,2));
    er=et1*et2;
    end
    if et1==0
        er=et1;
    end
    if er~=0
        Z1(t,3)=-1;
    end
       if er==0
        Z1(t,3)=1;
       end
end
        
N=length(M);

[row_m,~]=size(m);
p2 = randperm(row_m)';
[row_p2,colunm_p2]=size(p2);

for iu=1:row_p2
   
    
  ip=p2(iu,1);%choose the address of matched edges
  mm=m;
 ZZ=Z;

%search for each new matched edge with length(m)；
[x1,y1]=find(Z(:,1)==m(ip,1));[x2,y2]=find(Z(:,2)==m(ip,2));
delete_left_node=m(ip,1);
delete_right_node=m(ip,2);

xx=intersect(x1,x2);

ZZ(xx,:)=[];
% [check_PP,~]=ismember(ZZ(:,2)-N,R0)

%adept the new strategy
if length(ZZ)==0
    break;
end

edge=[ZZ(:,1);ZZ(:,2)];
re_edge=unique(edge);
[row_ZZ,colunm_ZZ]=size(ZZ);
re_ZZ=[];
for i=1:row_ZZ
   [~,pp1]=ismember(ZZ(i,1),re_edge);
   re_ZZ(i,1)=pp1;
   [~,pp2]=ismember(ZZ(i,2),re_edge);
   re_ZZ(i,2)=pp2;
end

%renumber the network node to reduce the complexity
BB=[];
[c,d]=size(re_ZZ);
for i=1:c
    BB(re_ZZ(i,1),re_ZZ(i,2))=1;
    BB(re_ZZ(i,2),re_ZZ(i,1))=1;
end
BB=sparse(BB);
% find matching in iterated biaprtite graph
F = matching(BB);
%identify different matching 
f=[];
N1=length(BB);
f(:,1)=[1:N1]';
f(:,2)=F(1:N1,1);
PP=[];kk=1;
for i=1:length(f)
    if f(i,2)>f(i,1)
        PP(kk,1)=f(i,1);PP(kk,2)=f(i,2);
        kk=kk+1;
    end
end


final_PP=[re_edge(PP(:,1)) re_edge(PP(:,2))-N];
[row_PP,colunm_PP]=size(final_PP);
for i=1:row_PP
    i
[check_PP,index]=ismember(final_PP(i,2),mm(:,2));
if index~=0
oi=final_PP(i,1)==mm(index,1);
if oi==0
     eva_index=1;
    break;
end
end

if index==0
     eva_index=1;
    break;
end

end


if i<row_PP-1
    eva_index=1;
    break;
end

end

%***************************************************************************        

end

% ---- 来源：Appendix/check_subspace.m ----
function [ check_B,CC] = check_subspace( TK,B,N )
%Fuction:Identify the target controllable subspace
%  Inputs:Tk----The Markov chain
%         B--all nodes
%         N---the number of nodes
%  Oytput:
%         check_B---the target controllable subspace
   first_element=TK{1,1};
   for  j=1:length(first_element(:,2))
       
       index_j=first_element(j,2);
       xx=index_j;
       search=first_element(j,1);
%        check_B(index_j,search)=1;
       MV(1,1)=search;
  for i=2:length(TK)
      
      element=TK{i,1};
%       [x,y]=find(element(:,2)==search);
      
      [x,y]=find(element(:,2)==search,1);
      if length(x)==0
          break;
      end
      zx=element(:,1);
      search=zx(x,1);
      MV(i,1)=search;
%         check_B(index_j,search)=1;
  end
  

  target_sub_space{j,1}=[index_j;MV];
   end
   
   
  check_B=zeros(N);
  for i=1:length(target_sub_space)
      ele=target_sub_space{i,1};
      for j=1:length(ele)
          if ismember(ele(j,1),B)~=0
          check_B(ele(1,1),ele(j,1))=1;
          end
      end
  end
   
   
 %实际上，第一步可以形成一个控制manner，并不影响变量之间的控制方式
[row_TK,colunm_row]=size(TK);%这一步没什么用
 for k=1:1
     each_manner=TK{k,1};
     %从每一步的each_manner中找控制方式
     [row_manner,colunm_manner]=size(each_manner);  
     manner_left=each_manner(:,1);manner_right=each_manner(:,2);
     
     for kj=1:row_manner
         each_node_left= manner_left(kj,1);
         ind_each_node_left=find(manner_left==each_node_left);
         search=manner_right(ind_each_node_left,1);
         
         inde=2;qw=1;

         while qw
            
              check_B(each_node_left,search)=1;
              [x,y]=find(manner_left==search);
              if length(x)==0
                  qw=0;
              end
              inde=inde+1;
             search= manner_right(x,1);
             
            if inde>row_manner+1
                qw=0;
            end
         end
     end
     
 end
  
CC=TK{1,1}(:,2);

end

% ---- 来源：Appendix/check_IIP2.m ----
function [dn1,fraction1,weight]=check_IIP2(B,check_B,CC) 
%%Function:calculate the minimum cover set
% Input：
%     check_B:target controllable subspace of each gene
% Output：
%     dn1----the drive nodes
%     fraction1 and weight----the weight of the driver nodes
%x = bintprog(f,A,b,Aeq,beq) solves the preceding problem with the additional equality constraint
% min f'*x
% A*x<=b,
% Aeq·x = beq,x binary
C=CC;
for i=1:length(C)
    check_B(C(i,1),C(i,1))=1;
end


[row_check_B,colunm_check_B]=size(check_B);
a=ones(row_check_B);b=a(:,1);c=diag(a(1,:));

f0 = b;% min f'*x

xc=zeros(row_check_B,1);
xc(B,1)=1;


add_f=ones(length(B),1);
f=[2*f0;-add_f];


N1=row_check_B+length(B);
A=[-check_B zeros(row_check_B,length(B))];
% A=[-check_B];
B1=zeros(row_check_B,1);
% C=CC;
for jg=1:length(C)
    B1(C(jg,1),1)=-1;
end

Aeq=zeros(length(B),N1);
for i=1:length(B)
    Aeq(i,B(i,1))=1;
    Aeq(i,row_check_B+i)=-1;
end
Beq=zeros(length(B),1);


% OptionsBint=optimset('MaxRLPIter',100000,'NodeSearchStrategy','bn',...
%     'MaxTime',inf,'TolXInteger', 1.e-10);
intcon=[1:length(f)]';
lb=zeros(length(f),1);
ub=ones(length(f),1);
x= intlinprog(f,intcon,A,B1,Aeq,Beq,lb,ub);
if length(x)~=0
x=full(x)
row_check_B
xx=x(1:row_check_B,1);


index=find(xx(:,1)==1);
M=length(index);
end

ddn= ones(1,M);
for i=1:M
 ddn(1,i)=index(i,1);
end
dn1=ddn;
fraction1=M/length(C);
weight=sum(ismember(dn1,B))-2*length(dn1);

end

% ---- 来源：Appendix/find_driver.m ----
function [driver_set] = find_driver( TK,RR )
%UNTITLED2 Summary of this function goes here
%   Detailed explanation goes here
all_driver=[];
for i=1:length(RR)
    all_nodes=RR{i,1};
    matched_nodes=TK{i,1};
    matched_nodes=matched_nodes(:,2);
    driver_nodes=setdiff(all_nodes,matched_nodes);
    all_driver=[all_driver;driver_nodes];

end

driver_set=unique(all_driver);
end

% ---- 来源：Appendix/matching.m ----
function [m,max_card_matching]=matching(A,varargin)
% MATCHING Compute a maximum cardinality matching
%
% m=matching(A) returns a matching between the vertices of an undirected
% graph.  A matching is a subset of edges where each vertex in incident on
% only one edge.  A maximum cardinality matching is the largest possible
% set of edges with this property.  The output from matching is a vector
% where m(v) = u if vertex v is matched to vertex u or m(v) = 0 if vertex v
% is not matched.  Consequently, sum(m>0)/2 is the cardinality of the
% matching.  Symmetry implies if m(v) = u, then m(u) = v.  
%
% [m,v]=matching(A) returns an optional parameter v, where v=1 if the
% matching was verified as maximum cardinality and v=0 otherwise.  
%
% [M,v]=matching(A,struct('matrix_output',1)) encodes the matching as a 
% sparse matrix so that nnz(M)/2 is the cardinality and A.*M is the set of 
% edges picked in the matching.
%
% The matching function will throw a warning if the edmonds algorithm
% failed (that is, v=0, but v should be 1) and if verification is enabled.
% (Please don't disable verification, it really isn't that expensive.)
%
% In the Boost graph library, a matching algorithm has three components:
% 1.  an initial matching
% 2.  augmenting path extension
% 3.  verification
% which allow us to build our own matching algorithms from these three
% components.  All possibilities for these options are implemented in the
% optional parameters to the matching function in MatlabBGL. 
%
% For sparse graphs, the call matching(A,struct('initial_match','none'))
% may work better.
%
% The greedy and extra_greedy initial match options create maximal
% matchings, which cannot be increased in size by adding edges and are at
% least half the cardinality of the maximum matching.  The call 
% [m,v] = matching(A,struct('augmenting_path','none')) computes a maximal
% matching and sets v = 1 if the matching is maximum too.  
%
% This method works on undirected graphs (symmetric matrices) and ignores
% edge weights.  
% The runtime is O(mn*alpha(m,n)).  The alpha function is the inverse
% Ackermann function and is <= 4 for all valid Matlab inputs.
%
% ...=matching(A,...) takes a set of
% key-value pairs or an options structure.  See set_matlab_bgl_options
% for the standard options. 
%   options.initial_match: choice of initial matching 
%     ['none' | 'greedy' | {'extra_greedy'}]
%   options.augmenting_path: [{'edmonds'} | 'none']
%   options.verify: verify output is maximum cardinality matching [0 | {1}]
%   options.matrix_output: return the matching as a sparse matrix [{0} | 1]
%
% Example:
%   load graphs/matching_example.mat
%   m = matching(A) 
%   sum(m>0)/2                % matching cardinality, should be 8
%   [m,v] = matching(A,struct('augmenting_path','none'))% not maximum matching


% David Gleich
% Copyright, Stanford University, 2007-2008

%% History
%  2007-07-08: Initial version
%  2008-10-07: Changed options parsing
%%

[trans check full2sparse] = get_matlab_bgl_options(varargin{:});
if full2sparse && ~issparse(A), A = sparse(A); end
if trans, end % input must be symmetric, so no need to transpose

options = struct('initial_match', 'extra_greedy', ...
    'augmenting_path', 'edmonds', ...
    'verify', 1, ...
    'matrix_output', 0);
options = merge_options(options, varargin{:});    

if check, check_matlab_bgl(A,struct('sym',1)); end % make sure the matrix is symmetric

[m,max_card_matching] = matching_mex(A, ...
    options.verify, ...
    lower(options.initial_match), ...
    lower(options.augmenting_path));

if options.verify && ~max_card_matching && ...
        strcmpi(options.augmenting_path,'edmonds') && ...
        nargout < 2
    % display a warning if they requested verification, it wasn't a maximal
    % matching, and they tried a non-trivial algorithm
    warning('matlab_bgl:notAMaximumMatching', ...
        'edmonds algorithm did not return a maximum cardinality matching');
end

if options.matrix_output
    mask = m>0;
    i = (1:size(A,1)); i = i(mask);
    m = m(mask);
    m = sparse(i,m,true(1),size(A,1),size(A,1));
end
end

% ---- 来源：Appendix/private/get_matlab_bgl_options.m ----
function [trans check full2sparse] = get_matlab_bgl_options(varargin)
% 
% Internal private function.
%
% Example:
%    Don't use this function!
%

%% History
%  2008-09-26: Changed to use merge_options instead
%%

doptions = set_matlab_bgl_default();
if nargin>0
    options = merge_options(doptions,varargin{:});
else
    options = doptions;
end

trans = ~options.istrans;
check = ~options.nocheck;
full2sparse = options.full2sparse;
end

% ---- 来源：Appendix/private/check_matlab_bgl.m ----
function check_matlab_bgl(A,options)
% CHECK_MATLAB_BGL Checks the input A for various properties
%
% check_matlab_bgl(A,options) throws an input error if...
%   A is not square
%   if options.values and A is not double valued
%   if options.sym = 1 and A is not symmetric
%   if options.flow_graph = 1 and A is not a flow graph data structure
%   if options.nosparse = 1 do not check if A is sparse
%   if options.nodefault = 1 then do not check default cases
%   if options.nodiag = 1 throw an error if A has any non-zero diagonal values

% David Gleich
% Copyright, Stanford University, 2006-2008

%% History
%  2007-04-20: Added nodefault option
%  2007-07-22: Fixed empty array error for noneg check
%  2008-09-23: Added no diagonal check, misc formatting fixes
%% 

if ~isfield(options, 'nodefault') || options.nodefault == 0
    if size(A,1) ~= size(A,2)
        error('matlab_bgl:invalidParameter', 'the matrix A must be square.');
    end
end

if isfield(options, 'values') && options.values == 1
    if ~isa(A,'double')
        error('matlab_bgl:invalidParameter', 'the matrix A must have double values.');
    end
end

if isfield(options, 'noneg') && options.noneg == 1
    v=min(min(A));
    if ~isempty(v) && v < 0
        error('matlab_bgl:invalidParameter', 'the matrix A must have non-negative values.');
    end
end

if isfield(options, 'sym') && options.sym == 1
    if ~isequal(A,A')
        error('matlab_bgl:invalidParameter', 'the matrix A must be symmetric.');
    end
end

if isfield(options, 'nosparse') && options.nosparse == 1
else
    if ~issparse(A)
        error('matlab_bgl:invalidParameter', 'the matrix A must be sparse.  (See set_matlab_bgl_default.)');
    end
end

if isfield(options,'nodiag') && options.nodiag == 1
    if any(diag(A))
        error('matlab_bgl:invalidParameter',...
            'the matrix A must not have any diagonal values')
    end
end
end

% ---- 来源：Appendix/private/merge_options.m ----
function options = merge_options(default_options,varargin)
% MERGE_OPTIONS Merge a set of default options with options from varargin
% The set of options in varargin can be a list of key,value pairs, or a
% struct with the same information.

% David F. Gleich
% Copyright, Stanford University, 2008

%% History
%  2008-09-25: Initial coding
%%

if ~isempty(varargin) && mod(length(varargin),2) == 0
    options = merge_structs(struct(varargin{:}),default_options);
elseif length(varargin)==1 && isstruct(varargin{1})
    options = merge_structs(varargin{1},default_options);
elseif ~isempty(varargin)
    error('matlag_bgl:optionsParsing',...
        'There were an odd number of key-value pairs of options specified');
else
    options = default_options;
end
end

% ---- 来源：Appendix/private/merge_structs.m ----
function S = merge_structs(A, B)
% MERGE_STRUCTS Merge two structures.
%
% S = merge_structs(A, B) makes the structure S have all the fields from A
% and B.  Conflicts are resolved by using the value in A.
%

%
% merge_structs.m
% David Gleich
%
% Revision 1.00
% 19 Octoboer 2005
%

S = A;

fn = fieldnames(B);

for ii = 1:length(fn)
    if (~isfield(A, fn{ii}))
        S.(fn{ii}) = B.(fn{ii});
    end;
end;
end

% ---- 来源：Appendix/set_matlab_bgl_default.m ----
function old_default = set_matlab_bgl_default(varargin)
% SET_MATLAB_BGL_DEFAULT Sets a default option for the Matlab BGL interface
%
% old_default = set_matlab_bgl_default(options) or
% old_default = set_matlab_bgl_default(...) for key-value pair version
% options.istrans: the input matrices are already transposed [{0} | 1]
% options.nocheck: skip the input checking [{0} | 1]
% options.full2sparse: convert full matrices to sparse [{0} | 1]
%
% to get the current set of default options, call
% options = set_matlab_bgl_default()
%
% These options can make the Matlab BGL interface more efficient by
% eliminating the copying operations that occur between Matlab's structures
% and the BGL structures.  However, they are more difficult to use and are
% disabled by default.
%
% Generally, they are best used when you want to perform a large series of
% computations.
%
% Example:
%   % tranpose the matrix initially...
%   At = A'
%   old_options = set_matlab_bgl_default(struct('istrans',1));
%   % perform a bunch of graph work with At...
%   d1 = dfs(At,1); d2 = dfs(At,2); ...
%   % restore the old options 
%   set_matlab_bgl_default(old_options);

% David Gleich
% Copyright, Stanford University, 2006-2008

%% History
%%

persistent default_options;
if ~isa(default_options,'struct')
    % initial default options
    default_options = struct('istrans', 0, 'nocheck', 0, 'full2sparse', 0);
end

if nargin == 0
    old_default = default_options;
else
    old_default = default_options;
    default_options = merge_options(default_options,varargin{:});
end
end

% ---- 来源：Code_construct_PGIN/SSN.m ----
function [ index_R,p ] = SSN( sample,ref )
%function:construct the SSN
%   Input:
%         sample:calculated sample
%          ref:the reference samples
%   Output:
%         adjacency_matrix:the network structure
%a example
% sample=new_T(:,1);
% ref=new_N;


[R,P]=corrcoef(ref');
final_R0=R;
final_R0(isnan(final_R0))=0;

NEW_data=[ref sample];
[R1,P1]=corrcoef(NEW_data');
final_R1=R1;
final_R1(isnan(final_R1))=0;

index_R=final_R1-final_R0;
[m,n]=size(ref);
Z=index_R./((1-final_R0.^2)/(n-1));
Z(Z==inf)=max(max(Z));
Z(Z==-inf)=-max(max(Z));
Z(isnan(Z))=0;

clear NEW_data final_R1 final_R0 R0 R1 P P1
p=1-normcdf(abs(Z));

end
