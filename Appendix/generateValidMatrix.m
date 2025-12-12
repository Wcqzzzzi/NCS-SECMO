function [matrix, CV] = generateValidMatrix(N, M, D, Cons)
    % 初始化参数
    maxBatchSize = 1000;       % 每批生成样本量
    candidatePool = [];        % 候选样本池
    maxAttempts = 20;          % 最大尝试批次数
    minPoolSize = N*10;        % 最小候选池容量
    
    % 候选样本生成策略
    for attempt = 1:maxAttempts
        % 批量生成随机样本
        candidates = randi([0 1], maxBatchSize, D);
        
        % 并行检查约束满足情况
        validMask = all(Cons * candidates' >= 1, 1);
        validCandidates = candidates(validMask, :);
        
        % 过滤重复样本（考虑已存在候选池和新增样本）
        if ~isempty(candidatePool)
            isNew = ~ismember(validCandidates, candidatePool, 'rows');
            validCandidates = validCandidates(isNew, :);
        end
        
        % 更新候选池
        candidatePool = unique([candidatePool; validCandidates], 'rows');
        
        % 提前终止条件
        if size(candidatePool, 1) >= minPoolSize
            break;
        end
    end

    % 最终样本选择
    if size(candidatePool, 1) < N
        error('无法生成足够有效样本，尝试：\n1. 放宽约束条件\n2. 增大maxAttempts\n3. 增加maxBatchSize');
    end
    
    % 随机选择并确保行唯一性
    selectedIdx = randperm(size(candidatePool, 1), N);
    matrix = candidatePool(selectedIdx, :);
    
    % 后验验证
    assert(size(unique(matrix, 'rows'), 1) == N, '行唯一性验证失败');
    
    % 计算约束满足情况
    cv1 = Cons * matrix';
    CV = sum(cv1 < 1, 1)';
    
    % 强制CV归零处理
    if any(CV > 0)
        % 找出不满足的样本进行修正（此处需要具体约束知识）
        error('约束校验失败，需要调整生成策略或检查约束条件');
    end
end