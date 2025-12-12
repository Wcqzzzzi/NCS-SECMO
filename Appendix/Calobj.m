function f=Calobj(pop,label,Cons,subnetwork_genes,subnetwork_adjacency,CC)
f=zeros(size(pop,1),3);
pop(pop>0.5)=1;
pop(pop<=0.5)=0;
f(:,1)=sum(pop,2)/length(label);
 nn=size(pop,1);
n=size(subnetwork_adjacency,1);
for pp=1:nn
    C = zeros(n);
    for ii = 1:length(CC)
        C(CC(ii), CC(ii)) = 1;
    end
    A = subnetwork_adjacency;
    B1=pop(pp,:);
    B = zeros(n);
    for i = 1:n
        if B1(i) == 1
            B(i, i) = 1;
        end
    end
    yfdata = readtable('BRCA_normal_yf.txt');
    gene_names = yfdata{:, 1};
    gene_values = yfdata{:, 2};
    y_f = [];
    for i3 = 1:length(subnetwork_genes)
        gene = subnetwork_genes{i3};
        idx = strcmp(gene_names, gene);
        if any(idx)
            y_f = [y_f; gene_values(idx)];
        end
    end
    x0data = readtable('BRCA_tumor_x0.txt');
    gene_names = x0data{:, 1};
    gene_values = x0data{:, 2};
    x0 = [];
    for i4 = 1:length(subnetwork_genes)
        gene = subnetwork_genes{i4};
        idx = strcmp(gene_names, gene);
        if any(idx)
            x0 = [x0; gene_values(idx)];
        end
    end
    t0 = 0;
    tf = 1;
    num_points = 100;
    tau = linspace(t0, tf, num_points);
    dt = (tf - t0) / (num_points - 1);
    [V, D] = eig(A);
    W = zeros(size(B, 1), size(B, 1));
    for i5 = 1:num_points
        tau_i = tau(i5);
        exp_D = diag(exp(diag(D) * (tf - tau_i))); %
        W_contribution = V * exp_D * V' * B * B' * V * exp_D * V';
        if i5 == 1 || i5 == num_points
            W = W + W_contribution * dt / 2;
        else
            W = W + W_contribution * dt;
        end
    end
    u_star = zeros(size(B, 1), num_points);
    pinv_matrix = pinv(C * W * C');
    for i6 = 1:num_points
        t_i = tau(i6);
        exp_At = expm(A' * (tf - t_i));
        exp_At0 = expm(A * (tf - t0));
        u_star(:, i6) = B' * exp_At * C' * pinv_matrix * ...
            (y_f - C * exp_At0 * x0);
    end
    J = 0.5 * trapz(tau, sum(u_star.^2, 1));
    f(pp,2)=J;
end
f(:,3)=1-pop*label/length(label);
end

