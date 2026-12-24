function report=selftest_NCS_SECMO_Problem(referenceRoot)
% Verify standalone construction, companion-code agreement and directed energy.
% referenceRoot is needed only for comparison with the original repository.
here=fileparts(mfilename('fullpath'));
if nargin<1, referenceRoot=fileparts(here); end
oldpath=path; olddir=pwd; oldrng=rng;
restore=onCleanup(@()restore_session(oldpath,olddir,oldrng)); %#ok<NASGU>
out=fullfile(here,'verification');
if ~exist(out,'dir'), mkdir(out); end
work=fullfile(referenceRoot,'tmp','problem_construction_test');
if ~exist(work,'dir'), mkdir(work); end
deployed=fullfile(work,'standalone');
if ~exist(deployed,'dir'), mkdir(deployed); end
if ~exist(fullfile(deployed,'private'),'dir'), mkdir(fullfile(deployed,'private')); end
copyfile(fullfile(here,'NCS_SECMO_Problem.m'),deployed);
copyfile(fullfile(here,'private',['matching_mex.',mexext]),fullfile(deployed,'private'));
manifest=jsondecode(fileread(fullfile(here,'source_manifest.json')));
for i=1:numel(manifest.source_files)
    source=fullfile(referenceRoot,manifest.source_files(i).source);
    assert(strcmp(sha256_file(source),manifest.source_files(i).sha256));
end

% First run with no repository, Appendix or example functions on the path.
restoredefaultpath; addpath(deployed); cd(work); clear NCS_SECMO_Problem;
assert(strcmp(which('NCS_SECMO_Problem'),fullfile(deployed,'NCS_SECMO_Problem.m')));
rng(123,'twister'); before=rng;
[p,ex]=NCS_SECMO_Problem();
assert(isequal(before,rng),'Constructing with a fixed seed changed the caller RNG.');
assert(p.D==9 && p.M==3 && p.nConstraints==3);
expectedCons=[1 1 0 0 0 0 0 0 0;0 0 0 1 1 0 0 0 0;0 0 0 0 0 0 1 1 0];
assert(isequal(p.Cons,expectedCons));
assert(all(ex.CV==0));
assert(max(abs(ex.F(:,1)-[1/3;1/3;2/3;1]))<1e-12);
assert(max(abs(ex.F(:,3)-[2/3;1;2/3;2/3]))<1e-12);
scale=max(sum(abs(ex.input.subnetwork_adjacency),2));
assert(isequal(p.subnetwork_adjacency,ex.input.subnetwork_adjacency/scale));
assert(max(sum(abs(p.subnetwork_adjacency),2))<=1+1e-12);
[requiredFiles,products]=matlab.codetools.requiredFilesAndProducts(which('NCS_SECMO_Problem'));
repositoryLeaks=requiredFiles(startsWith(requiredFiles,referenceRoot) & ~startsWith(requiredFiles,deployed));
assert(isempty(repositoryLeaks),'Standalone build depends on an original repository file.');

% Every binary decision: CV and inequality signs, plus a numerical rank audit.
X=dec2bin(0:511,9)-'0';
[allCV,g]=NCS_SECMO_Problem('constraints',p,X);
assert(isequal(allCV,sum(X*p.Cons'<1,2)));
assert(isequal(allCV==0,all(g<=0,2)));
assert(sum(allCV==0)==216);
assert(isequal(p.Aineq,-p.Cons) && all(p.bineq==-1));
numRankFeasible=0;
for i=1:size(X,1)
    term=diag(X(i,:)); K=term;
    for j=1:8, term=p.subnetwork_adjacency*term; K=[K term]; end %#ok<AGROW>
    r=rank(p.C*K); numRankFeasible=numRankFeasible+(r==3);
    assert(allCV(i)>0 || r==3,'Linear-feasible solution fails numerical output rank.');
end
assert(numRankFeasible==511);

% Explicit file inputs reproduce Main's mapping, including unmatched names.
fixtures=fullfile(work,'fixtures'); if ~exist(fixtures,'dir'), mkdir(fixtures); end
subnetwork_adjacency=ex.input.subnetwork_adjacency;
subnetwork_genes=ex.input.subnetwork_genes;
save(fullfile(fixtures,'network.mat'),'subnetwork_adjacency','subnetwork_genes');
m=ex.input.label; save(fullfile(fixtures,'label.mat'),'m');
permutation=[4 2 1 5 3 8 9 6 7];
subnetwork_genes=[p.subnetwork_genes(permutation);{'absent_target'}];
label=double(ismember(subnetwork_genes,{'v2','v5','v8','absent_target'}));
save(fullfile(fixtures,'targets.mat'),'subnetwork_genes','label');
reliable_interactions=[p.subnetwork_genes(p.z(:,1)),p.subnetwork_genes(p.z(:,2));{'unknown_gene','v2'}];
save(fullfile(fixtures,'interactions.mat'),'reliable_interactions');
normalData=table(p.subnetwork_genes,p.y_f,'VariableNames',{'gene','value'});
tumorData=table(p.subnetwork_genes,p.x0,'VariableNames',{'gene','value'});
writetable(normalData(permutation,:),fullfile(fixtures,'normal.txt'),'Delimiter','\t');
writetable(tumorData(permutation,:),fullfile(fixtures,'tumor.txt'),'Delimiter','\t');
files=struct('NetworkFile',fullfile(fixtures,'network.mat'),...
    'LabelFile',fullfile(fixtures,'label.mat'),'TargetFile',fullfile(fixtures,'targets.mat'),...
    'InteractionFile',fullfile(fixtures,'interactions.mat'),...
    'NormalExpressionFile',fullfile(fixtures,'normal.txt'),...
    'TumorExpressionFile',fullfile(fixtures,'tumor.txt'));
mapped=NCS_SECMO_Problem('build',files);
assert(isequal(mapped.CC,p.CC) && isequal(mapped.z,p.z));
assert(isequal(mapped.Cons,p.Cons) && isequal(mapped.x0,p.x0) && isequal(mapped.y_f,p.y_f));
assert(mapped.mapping.unmapped_interactions==1);
assert(isequal(mapped.mapping.unmapped_target_genes,{'absent_target'}));
bad=files;
writetable(normalData(2:end,:),fullfile(fixtures,'missing.txt'),'Delimiter','\t');
bad.NormalExpressionFile=fullfile(fixtures,'missing.txt');
expect_error(@()NCS_SECMO_Problem('build',bad),'NCS:MissingExpression');
writetable([normalData;normalData(1,:)],fullfile(fixtures,'duplicate.txt'),'Delimiter','\t');
bad.NormalExpressionFile=fullfile(fixtures,'duplicate.txt');
expect_error(@()NCS_SECMO_Problem('build',bad),'NCS:DuplicateExpression');
expect_error(@()p.Calobj(ones(2,8)),'NCS:Population');
expect_error(@()p.Calobj(nan(1,9)),'NCS:Population');
assert(isequal(p.Calcv(ex.X(1,:)'),0));
assert(isequal(size(p.Calobj(zeros(0,9))),[0 3]));
assert(isempty(p.Calcv(zeros(0,9))));

% Compact desired output and Main's trailing-node reduction.
d=ex.input; d.y_f=p.y_f(p.CC); compact=NCS_SECMO_Problem('build',d);
assert(isequal(compact.y_f,p.y_f));
trailing=ex.input;
trailing.subnetwork_adjacency=blkdiag(trailing.subnetwork_adjacency,0);
trailing.subnetwork_genes{10,1}='v10'; trailing.label(10)=0;
trailing.x0(10)=3; trailing.y_f(10)=4;
trimmed=NCS_SECMO_Problem('build',trailing);
assert(trimmed.D==9 && isequal(trimmed.mapping.trimmed_indices,10));
assert(isequal(trimmed.All_Check_B,p.All_Check_B));
assert(isequal(trimmed.x0,p.x0) && isequal(trimmed.y_f,p.y_f));
retained=NCS_SECMO_Problem('build',trailing,struct('AllowLegacyTrailingTrim',false));
assert(retained.D==10 && isempty(retained.mapping.trimmed_indices));
second=NCS_SECMO_Problem('build',ex.input,struct('SubspaceIndex',2));
assert(isequal(second.Cons,p.All_Check_B{2}(p.CC,:)));

% The added one-layer guard must terminate for an acyclic linking graph.
small=struct('subnetwork_adjacency',zeros(5),...
    'subnetwork_genes',{{'a';'b';'c';'d';'e'}},...
    'label',[1;0;1;0;0],'CC',[2;4],'z',[1 2 1;3 4 1;5 4 1],...
    'x0',ones(5,1),'y_f',zeros(5,1));
singleLayer=NCS_SECMO_Problem('build',small);
assert(singleLayer.Calcv(ones(1,5))==0);

% All objective evaluations happen before original functions are on the path.
rng(77,'twister');
testX=[ex.X;zeros(1,9);ones(1,9);rand(10,9);0.5*ones(1,9)];
[F,CV]=p.evaluate(testX);
assert(isequal(F,p.Calobj(testX)) && isequal(CV,p.Calcv(testX)));
independentF=independent_objectives(testX,p);
independentError=relative_error(F,independentF);
assert(independentError<1e-8,'Independent direct-expm energy disagrees.');
save(fullfile(work,'problem_roundtrip.mat'),'p');
loaded=load(fullfile(work,'problem_roundtrip.mat'),'p');
assert(isequal(loaded.p.Calcv(testX),CV));
assert(isequaln(loaded.p.Calobj(testX),F));

% Reference calls are isolated to this last phase.
addpath(referenceRoot);
addpath(fullfile(referenceRoot,'Appendix'));
addpath(fullfile(referenceRoot,'Code_construct_PGIN'));
rng(11,'twister');
originalLog=evalc('[originalCheckB,originalDrivers]=Greedy_OBP_MCMC(p.z,find(p.label),p.CC);');
write_utf8(fullfile(out,'original_constraint_reference.log'),originalLog);
assert(isequal(p.All_Check_B,originalCheckB),'An extracted subspace differs from the original Greedy/OBP/MCMC.');
assert(isequal(p.driver_result,originalDrivers),'Driver sampling differs from original.');
writetable(normalData,fullfile(fixtures,'BRCA_normal_yf.txt'),'Delimiter','\t');
writetable(tumorData,fullfile(fixtures,'BRCA_tumor_x0.txt'),'Delimiter','\t');
cd(fixtures);
originalF=Calobj(testX,p.label,p.Cons,p.subnetwork_genes,p.subnetwork_adjacency,p.CC,normalData,tumorData);
originalCV=Calcv(testX,p.Cons);
originalError=relative_error(F,originalF);
assert(originalError<1e-12 && isequal(CV,originalCV));
assert(isequal(allCV,Calcv(X,p.Cons)));

% SSN and the single-patient network pipeline against the original equations.
rng(19,'twister'); G=6;
raw=struct('normal_reference',randn(G,25),...
    'tumor_sample',[12;-10;8;-7;4;-6],'normal_sample',randn(G,1),...
    'gene_names',{{'g1';'g2';'g3';'g4';'g5';'g6'}},'New_A',ones(G)-eye(G));
net=NCS_SECMO_Problem('pgin',raw);
[R0,P]=SSN(raw.tumor_sample,raw.normal_reference);
[R1,P1]=SSN(raw.normal_sample,raw.normal_reference);
P(isnan(P))=0; P(abs(P)>=0.05)=0; P(P~=0)=1;
P1(isnan(P1))=0; P1(abs(P1)>=0.05)=0; P1(P1~=0)=1;
R=abs(log2(abs(R0./R1))); R(isnan(R))=0;
originalNetwork=abs(P-P1).*R.*raw.New_A;
originalNetwork(isnan(originalNetwork))=0; originalNetwork(originalNetwork==inf)=0;
scores=sum(originalNetwork); nodes=find(scores~=0)';
originalA=originalNetwork(nodes,nodes); originalA(originalA~=0)=1;
assert(isequal(net.subnetwork_adjacency_raw,originalA));
assert(isequal(net.subnetwork_adjacency,originalA/max(sum(abs(originalA),2))));
assert(isequal(net.subnetwork_genes,raw.gene_names(nodes)));

for i=1:numel(manifest.source_files)
    source=fullfile(referenceRoot,manifest.source_files(i).source);
    assert(strcmp(sha256_file(source),manifest.source_files(i).sha256),'Original file was modified.');
end
report=struct('passed',true,'matlab_version',version,...
    'standalone_without_repository_path',true,'external_repository_dependencies',{repositoryLeaks},...
    'sampled_subspaces',numel(p.All_Check_B),'all_subspaces_equal_original',true,...
    'sampled_drivers_equal_original',true,'binary_decisions_checked',512,...
    'linear_feasible_count',sum(allCV==0),'numerical_rank_feasible_count',numRankFeasible,...
    'all_linear_feasible_pass_original_rank',true,'objective_test_cases',size(testX,1),...
    'original_objectives_max_relative_error',originalError,...
    'independent_objectives_max_relative_error',independentError,...
    'objective_order',{{'driver_fraction','control_energy','prior_target_loss'}},...
    'file_mapping_and_expression_alignment',true,'missing_and_duplicate_expression_rejected',true,...
    'subspace_selection_checked',true,'legacy_tail_trim_checked',true,...
    'one_layer_markov_guard_checked',true,'ssn_network_equal_original',true,...
    'rng_restored',true,'save_reload_checked',true,'sources_match_recorded_manifest',true,...
    'implementation_epoch','normalized_directed_energy_v2',...
    'required_products',{products});
write_utf8(fullfile(out,'verification.json'),jsonencode(report,'PrettyPrint',true));
write_utf8(fullfile(out,'construction.log'),p.constructionLog);
save(fullfile(out,'example_problem.mat'),'p','ex','report');
inventory=NCS_SECMO_Problem('inventory');
writetable(inventory,fullfile(out,'source_inventory.csv'),'Encoding','UTF-8');
disp(report);
fprintf('PASS: 独立问题构建、原函数一致性、512点可行性、目标独立复算及文件映射均通过。\n');
end

function F=independent_objectives(X,p)
X=double(X>0.5); n=p.D; tau=linspace(0,1,100);
C=eye(n); C=C(p.CC,:);
delta=p.y_f(p.CC)-C*expm(p.subnetwork_adjacency)*p.x0;
Phi=zeros(n,n,100);
for k=1:100, Phi(:,:,k)=expm(p.subnetwork_adjacency*(1-tau(k))); end
weights=ones(1,100)/99; weights([1 end])=weights([1 end])/2;
F=[sum(X,2)/n,zeros(size(X,1),1),1-X*p.label/n];
for i=1:size(X,1)
    B=diag(X(i,:)); W=zeros(n);
    for k=1:100, PB=Phi(:,:,k)*B; W=W+weights(k)*(PB*PB'); end
    q=pinv(C*W*C')*delta; u=zeros(n,100);
    if norm(C*W*C'*q-delta)/max(1,norm(delta))>1e-7
        F(i,2)=Inf; continue;
    end
    for k=1:100, u(:,k)=B'*Phi(:,:,k)'*C'*q; end
    F(i,2)=0.5*trapz(tau,sum(u.^2,1));
end
end

function value=relative_error(A,B)
assert(isequal(isfinite(A),isfinite(B)),'Finite/unreachable energy classifications disagree.');
valid=isfinite(A) & isfinite(B);
value=max(abs(A(valid)-B(valid))./max(1,abs(B(valid))));
end

function expect_error(f,id)
try
    f();
catch e
    assert(strcmp(e.identifier,id),'Wrong error: expected %s, got %s: %s',id,e.identifier,e.message);
    return;
end
error('selftest:MissingError','Expected error %s was not raised.',id);
end

function h=sha256_file(file)
fid=fopen(file,'rb'); assert(fid~=-1); c=onCleanup(@()fclose(fid)); %#ok<NASGU>
bytes=fread(fid,inf,'*uint8'); md=java.security.MessageDigest.getInstance('SHA-256');
md.update(bytes); h=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2)',1,[]));
end

function write_utf8(file,text)
fid=fopen(file,'w','n','UTF-8'); assert(fid~=-1); c=onCleanup(@()fclose(fid)); %#ok<NASGU>
fwrite(fid,unicode2native(text,'UTF-8'),'uint8');
end

function restore_session(p,d,r)
cd(d); path(p); rng(r);
end
