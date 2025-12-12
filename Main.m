clc,clear,warning('off', 'all');
%**************************************Part1:load data***********************
path='...\BRCA\sample_result_';% Take BRCA as an example
path1='...\label\BRCA';
path2='...\BRCA_node_net\DE_BRCA_sample_result_';% The path of 'Main,m' on the user's computer and '\' need reserve.
for i=1
    load ([path2,num2str(i)]);
    label8=label;
    subnetwork_genes8= subnetwork_genes;
    clear subnetwork_adjacency  subnetwork_genes label
    load ([path,num2str(i)]);
    load('GIN_network_information.mat');
    clear scores label
    indices = find(label8);
    selected_genes = subnetwork_genes8(indices);
    result1 = [];
    for i1 = 1:length(selected_genes)
        gene = selected_genes{i1};
        idx = find(strcmp(subnetwork_genes, gene));
        if ~isempty(idx)
            result1 = [result1; idx];
        end
    end
    targets_nodes=result1;
    load ([path1,num2str(i)]);
    label=m;
    clear m
    name = strcat('CMMDG_BRCA_', num2str(i));
    net=subnetwork_adjacency;
    gene_names = subnetwork_genes;
    num_interactions = size(reliable_interactions, 1);
    mapped_interactions = cell(num_interactions, 2);
    valid_rows = false(num_interactions, 1);
    for i2 = 1:num_interactions
        gene1 = reliable_interactions{i2, 1};
        gene2 = reliable_interactions{i2, 2};
        [is_member1, idx1] = ismember(gene1, gene_names);
        [is_member2, idx2] = ismember(gene2, gene_names);
        if is_member1 && is_member2
            mapped_interactions{i2, 1} = idx1;
            mapped_interactions{i2, 2} = idx2;
            valid_rows(i2) = true;
        end
    end
    mapped_interactions = mapped_interactions(valid_rows, :);
    result = mapped_interactions;
    zz=cell2mat(result);
    aaa=size(zz,1);
    zzz=ones(aaa,1);
    zz=[zz,zzz];
    constrained_nodes= find(label ~= 0);
    z=zz;
    BB=constrained_nodes;
    CC=targets_nodes;
    [All_Check_B,driver_result] = Greedy_OBP_MCMC(z,BB,CC);
    num_rows = size(All_Check_B, 1);
    for j = 1
        matrix = All_Check_B{j, 1};
        Cons = matrix(CC, :);
        hang1 = size(gene_names, 1);
        hang2 = size(Cons, 2);
        if hang1 > hang2
            rowsToDelete = hang1 - hang2;
            gene_names(end-rowsToDelete+1:end, :) = [];
            label(end-rowsToDelete+1:end, :) = [];
            subnetwork_genes(end-rowsToDelete+1:end, :) = [];
            subnetwork_adjacency(end-rowsToDelete+1:end, :) = [];
            subnetwork_adjacency(:,end-rowsToDelete+1:end) = [];
        end
        runtimes=1;
        for k=1:runtimes
            [A11,A1,FE]=NCS_SECMO_EA(label,Cons,subnetwork_genes,subnetwork_adjacency,CC);
        end  
        output_folder = '...\';
        folder_name = fullfile(output_folder, ['BRCA_', num2str(i), '_checkB_', num2str(j)]);
        if ~exist(folder_name, 'dir')
            mkdir(folder_name);
        end
        save(fullfile(folder_name, 'NCS_SECMO.mat'), 'z', 'BB', 'CC',  'All_Check_B','A1','A11','Cons','FE');
    end
end