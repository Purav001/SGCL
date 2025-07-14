# ----------------------------------------------------------- ramndom walk + TNE ------------------------------------------------------------



import numpy as np
import torch
import dgl
import random


def generate_mask(mask_ratio, row, column):
    arr_mask_ratio = np.random.uniform(0, 1, size=(row, column))
    arr_mask = np.ma.masked_array(arr_mask_ratio, mask=(arr_mask_ratio < mask_ratio)).filled(0)
    arr_mask = np.ma.masked_array(arr_mask, mask=(arr_mask >= mask_ratio)).filled(1)
    return arr_mask


def generate_attr_graph(g, args):
    feature = g.ndata['feature']
    attr_noise = np.random.normal(loc=0, scale=0.1, size=(feature.shape[0], feature.shape[1]))
    attr_mask = generate_mask(args.mask_ratio, row=feature.shape[0], column=feature.shape[1])
    noise_feature = feature * attr_mask + (1 - attr_mask) * attr_noise
    g_attr = g.clone()
    g_attr.ndata['feature'] = noise_feature.float()
    return g_attr


def generate_rw_sb_augmented_graph(g, args, num_walks=10, walk_length=4):
    g_aug = g.clone()
    flipped = 0
    total_walks = 0

    for etype in args.edge_type:
        u, v = g.edges(etype=etype)
        edge_dict = {(u[i].item(), v[i].item()): etype for i in range(len(u))}

        for node in range(g.num_nodes()):
            for _ in range(num_walks):
                walk = [node]
                current = node

                for _ in range(walk_length):
                    successors = g.successors(current, etype=etype)
                    if len(successors) == 0:
                        break
                    next_node = successors[random.randint(0, len(successors) - 1)].item()
                    walk.append(next_node)
                    current = next_node

                if len(walk) < 3:
                    continue

                i, j, k = walk[-3], walk[-2], walk[-1]
                if (i, j) in edge_dict and (j, k) in edge_dict and (i, k) in edge_dict:
                    s1 = 1 if edge_dict[(i, j)] == 'positive' else -1
                    s2 = 1 if edge_dict[(j, k)] == 'positive' else -1
                    s3 = 1 if edge_dict[(i, k)] == 'positive' else -1
                    if s1 * s2 * s3 < 0:
                        try:
                            eid = g_aug.edge_ids(i, k, etype=edge_dict[(i, k)])
                            new_etype = 'negative' if edge_dict[(i, k)] == 'positive' else 'positive'
                            g_aug.remove_edges(eid, etype=edge_dict[(i, k)])
                            g_aug.add_edges(i, k, etype=new_etype)
                            flipped += 1
                        except:
                            continue
                total_walks += 1

    print(f"RW-SB: Performed {total_walks} signed walks. Flipped {flipped} edges to restore balance.")
    g_aug.ndata['feature'] = g.ndata['feature'].float()
    return g_aug


def compute_total_net_effect_centrality(g):
    num_nodes = g.num_nodes()
    pos_counts = np.zeros(num_nodes)
    neg_counts = np.zeros(num_nodes)

    if 'positive' in g.etypes:
        u_pos, v_pos = g.edges(etype='positive')
        for i in range(len(u_pos)):
            pos_counts[u_pos[i].item()] += 1
            pos_counts[v_pos[i].item()] += 1

    if 'negative' in g.etypes:
        u_neg, v_neg = g.edges(etype='negative')
        for i in range(len(u_neg)):
            neg_counts[u_neg[i].item()] += 1
            neg_counts[v_neg[i].item()] += 1

    total_effect = pos_counts + neg_counts
    net_effect = pos_counts - neg_counts

    # Normalize both
    total_effect = total_effect / np.maximum(total_effect.max(), 1e-8)
    net_effect = net_effect / np.maximum(np.abs(net_effect).max(), 1e-8)

    # Weighted sum (alpha = 0.5)
    alpha = 0.5
    tne_score = alpha * total_effect + (1 - alpha) * net_effect

    return {i: tne_score[i] for i in range(num_nodes)}


def generate_centrality_augmented_graph(g, args, cached_scores=None):
    g_aug = g.clone()

    if cached_scores is None:
        print("TNE: Computing total/net effect centrality scores...")
        centrality = compute_total_net_effect_centrality(g)
    else:
        print("TNE: Using cached centrality scores...")
        centrality = cached_scores

    flipped = 0
    for etype in args.edge_type:
        u, v = g.edges(etype=etype)
        for i in range(len(u)):
            uc = centrality.get(u[i].item(), 0)
            vc = centrality.get(v[i].item(), 0)
            diff = abs(uc - vc)
            if diff > 0.1 and random.random() < args.mask_ratio:
                try:
                    eid = g_aug.edge_ids(u[i], v[i], etype=etype)
                    new_etype = 'negative' if etype == 'positive' else 'positive'
                    g_aug.remove_edges(eid, etype=etype)
                    g_aug.add_edges(u[i], v[i], etype=new_etype)
                    flipped += 1
                except:
                    continue

    print(f"TNE: Flipped {flipped} edges based on total/net effect centrality.")
    g_aug.ndata['feature'] = g.ndata['feature'].float()
    return g_aug, centrality


def GraphAug(g, args):
    g_attr = generate_rw_sb_augmented_graph(g, args)
    g_stru, _ = generate_centrality_augmented_graph(g, args)
    return g_attr, g_stru






# ----------------------------------------------------------- ramndom walk + SB ------------------------------------------------------------


# import numpy as np
# import torch
# import dgl
# import random
# import networkx as nx
# from scipy.sparse import csr_matrix
# from scipy.sparse.linalg import eigs


# def generate_mask(mask_ratio, row, column):
#     arr_mask_ratio = np.random.uniform(0, 1, size=(row, column))
#     arr_mask = np.ma.masked_array(arr_mask_ratio, mask=(arr_mask_ratio < mask_ratio)).filled(0)
#     arr_mask = np.ma.masked_array(arr_mask, mask=(arr_mask >= mask_ratio)).filled(1)
#     return arr_mask


# def generate_attr_graph(g, args):
#     feature = g.ndata['feature']
#     attr_noise = np.random.normal(loc=0, scale=0.1, size=(feature.shape[0], feature.shape[1]))
#     attr_mask = generate_mask(args.mask_ratio, row=feature.shape[0], column=feature.shape[1])
#     noise_feature = feature * attr_mask + (1 - attr_mask) * attr_noise
#     g_attr = g.clone()
#     g_attr.ndata['feature'] = noise_feature.float()
#     return g_attr


# def generate_rw_sb_augmented_graph(g, args, num_walks=10, walk_length=4):
#     g_aug = g.clone()
#     flipped = 0
#     total_walks = 0

#     for etype in args.edge_type:
#         u, v = g.edges(etype=etype)
#         edge_dict = {(u[i].item(), v[i].item()): etype for i in range(len(u))}

#         for node in range(g.num_nodes()):
#             for _ in range(num_walks):
#                 walk = [node]
#                 current = node
#                 sign_seq = []

#                 for _ in range(walk_length):
#                     successors = g.successors(current, etype=etype)
#                     if len(successors) == 0:
#                         break
#                     next_node = successors[random.randint(0, len(successors) - 1)].item()
#                     walk.append(next_node)
#                     sign_seq.append(1 if etype == 'positive' else -1)
#                     current = next_node

#                 if len(walk) < 3:
#                     continue

#                 # Check balance of the last triangle (i,j,k)
#                 i, j, k = walk[-3], walk[-2], walk[-1]
#                 if (i, j) in edge_dict and (j, k) in edge_dict and (i, k) in edge_dict:
#                     s1 = 1 if edge_dict[(i, j)] == 'positive' else -1
#                     s2 = 1 if edge_dict[(j, k)] == 'positive' else -1
#                     s3 = 1 if edge_dict[(i, k)] == 'positive' else -1
#                     if s1 * s2 * s3 < 0:
#                         try:
#                             eid = g_aug.edge_ids(i, k, etype=edge_dict[(i, k)])
#                             new_etype = 'negative' if edge_dict[(i, k)] == 'positive' else 'positive'
#                             g_aug.remove_edges(eid, etype=edge_dict[(i, k)])
#                             g_aug.add_edges(i, k, etype=new_etype)
#                             flipped += 1
#                         except:
#                             continue
#                 total_walks += 1

#     print(f"RW-SB: Performed {total_walks} walks. Flipped {flipped} edges.")
#     g_aug.ndata['feature'] = g.ndata['feature'].float()
#     return g_aug


# def compute_social_balance_centrality(g):
#     """
#     Eigenvector centrality on balance-aware signed adjacency matrix.
#     Positive edges: +1, Negative edges: -1
#     """
#     num_nodes = g.num_nodes()
#     adj = np.zeros((num_nodes, num_nodes))

#     for etype in ['positive', 'negative']:
#         u, v = g.edges(etype=etype)
#         sign = 1 if etype == 'positive' else -1
#         for i in range(len(u)):
#             adj[u[i].item(), v[i].item()] = sign

#     A = csr_matrix(adj)
#     vals, vecs = eigs(A, k=1, which='LR')
#     centrality = np.abs(vecs[:, 0].real)
#     centrality = centrality / np.max(centrality)

#     return {i: centrality[i] for i in range(num_nodes)}


# def generate_centrality_augmented_graph(g, args, cached_scores=None):
#     g_aug = g.clone()

#     if cached_scores is None:
#         print("SB: Computing centrality scores...")
#         centrality = compute_social_balance_centrality(g)
#     else:
#         print("SB: Using cached centrality scores...")
#         centrality = cached_scores

#     flipped = 0
#     for etype in args.edge_type:
#         u, v = g.edges(etype=etype)
#         for i in range(len(u)):
#             uc = centrality.get(u[i].item(), 0)
#             vc = centrality.get(v[i].item(), 0)
#             score = abs(uc - vc)

#             if score > 0.1 and random.random() < args.mask_ratio:
#                 try:
#                     eid = g_aug.edge_ids(u[i], v[i], etype=etype)
#                     new_etype = 'negative' if etype == 'positive' else 'positive'
#                     g_aug.remove_edges(eid, etype=etype)
#                     g_aug.add_edges(u[i], v[i], etype=new_etype)
#                     flipped += 1
#                 except:
#                     continue

#     print(f"Flipped {flipped} edges based on Social-Balance difference.")
#     g_aug.ndata['feature'] = g.ndata['feature'].float()
#     return g_aug, centrality


# def GraphAug(g, args):
#     g_attr = generate_rw_sb_augmented_graph(g, args)
#     g_stru, _ = generate_centrality_augmented_graph(g, args)
#     return g_attr, g_stru








# ----------------------------------------------------------- ramndom walk + HCS ------------------------------------------------------------

# import numpy as np
# import torch
# import dgl
# import random
# import networkx as nx
# from dgl import to_homogeneous
# from networkx.algorithms.link_analysis.pagerank_alg import pagerank
# from networkx.algorithms.centrality import eigenvector_centrality_numpy


# def generate_mask(mask_ratio, row, column):
#     arr_mask_ratio = np.random.uniform(0, 1, size=(row, column))
#     arr_mask = np.ma.masked_array(arr_mask_ratio, mask=(arr_mask_ratio < mask_ratio)).filled(0)
#     arr_mask = np.ma.masked_array(arr_mask, mask=(arr_mask >= mask_ratio)).filled(1)
#     return arr_mask


# def generate_attr_graph(g, args):
#     feature = g.ndata['feature']
#     attr_noise = np.random.normal(loc=0, scale=0.1, size=(feature.shape[0], feature.shape[1]))
#     attr_mask = generate_mask(args.mask_ratio, row=feature.shape[0], column=feature.shape[1])
#     noise_feature = feature * attr_mask + (1 - attr_mask) * attr_noise
#     g_attr = g
#     g_attr.ndata['feature'] = noise_feature.float()
#     return g_attr


# def generate_rw_sb_augmented_graph(g, args):
#     new_g = g.clone()
#     num_walks = 10
#     walk_length = 4
#     flipped = 0
#     for _ in range(num_walks):
#         for etype in args.edge_type:
#             for node in range(g.num_nodes()):
#                 walk = [node]
#                 for _ in range(walk_length):
#                     out_edges = new_g.out_edges(walk[-1], form='uv', etype=etype)
#                     if len(out_edges[1]) == 0:
#                         break
#                     next_node = out_edges[1][random.randint(0, len(out_edges[1]) - 1)].item()
#                     walk.append(next_node)
#                 if len(walk) < 3:
#                     continue
#                 i, j, k = walk[-3], walk[-2], walk[-1]
#                 sign_ij = 1 if etype == 'positive' else -1
#                 sign_jk = 1 if etype == 'positive' else -1
#                 sign_ik = 1 if etype == 'positive' else -1
#                 product = sign_ij * sign_jk * sign_ik
#                 if product == -1:
#                     try:
#                         eid = new_g.edge_ids(i, k, etype=etype)
#                         new_g.remove_edges(eid, etype=etype)
#                         new_etype = 'negative' if etype == 'positive' else 'positive'
#                         new_g.add_edges(i, k, etype=new_etype)
#                         flipped += 1
#                     except:
#                         continue
#     print(f"RW-SB: Flipped {flipped} edges for structural balance.")
#     new_g.ndata['feature'] = new_g.ndata['feature'].float()
#     return new_g


# def compute_hybrid_centrality(g, lambda_val=0.5):
#     # Convert to homogeneous graph
#     g_homo = dgl.to_homogeneous(g)
#     G = dgl.to_networkx(g_homo)

#     # Compute PageRank and secondary effect centrality (here using degree as a placeholder)
#     pagerank_scores = nx.pagerank(G)
#     degree_scores = dict(G.degree())

#     # Normalize scores
#     max_pr = max(pagerank_scores.values())
#     max_deg = max(degree_scores.values())

#     for k in pagerank_scores:
#         pagerank_scores[k] /= max_pr
#     for k in degree_scores:
#         degree_scores[k] /= max_deg

#     # Compute hybrid centrality as a dictionary
#     hybrid_centrality = {
#         k: lambda_val * pagerank_scores.get(k, 0) + (1 - lambda_val) * degree_scores.get(k, 0)
#         for k in G.nodes()
#     }
#     return hybrid_centrality




# def generate_centrality_augmented_graph(g, args, cached_hcs=None):
#     g_aug = g.clone()
#     if cached_hcs is None:
#         print("HCS: Computing hybrid centrality scores...")
#         hybrid_centrality = compute_hybrid_centrality(g)
#     else:
#         print("HCS: Using cached hybrid centrality scores...")
#         hybrid_centrality = cached_hcs

#     flipped = 0
#     for etype in args.edge_type:
#         u, v = g.edges(etype=etype)
#         for i in range(len(u)):
#             u_centrality = hybrid_centrality.get(u[i].item(), 0)
#             v_centrality = hybrid_centrality.get(v[i].item(), 0)
#             score = abs(u_centrality - v_centrality)
#             if score > 0.01 and random.random() < args.mask_ratio:
#                 try:
#                     eid = g_aug.edge_ids(u[i], v[i], etype=etype)
#                     g_aug.remove_edges(eid, etype=etype)
#                     new_etype = 'negative' if etype == 'positive' else 'positive'
#                     g_aug.add_edges(u[i], v[i], etype=new_etype)
#                     flipped += 1
#                 except:
#                     continue
#     print(f"HCS: Flipped {flipped} edges based on centrality.")
#     g_aug.ndata['feature'] = g_aug.ndata['feature'].float()
#     return g_aug, hybrid_centrality


# def GraphAug(g, args):
#     g_attr = generate_rw_sb_augmented_graph(g, args)
#     g_stru, _ = generate_centrality_augmented_graph(g, args)
#     return g_attr, g_stru
