	.text
	.file	"fused_softmax_cross_entropy!"
	.section	.rodata.cst16,"aM",@progbits,16
	.p2align	4, 0x0                          # -- Begin function julia_fused_softmax_cross_entropy!_4703
.LCPI0_0:
	.short	1                               # 0x1
	.short	1                               # 0x1
	.short	1                               # 0x1
	.short	1                               # 0x1
	.short	1                               # 0x1
	.short	1                               # 0x1
	.short	1                               # 0x1
	.short	1                               # 0x1
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0
.LCPI0_1:
	.long	0x3fb8aa3b                      # float 1.44269502
.LCPI0_2:
	.long	0xbf317200                      # float -0.693145751
.LCPI0_3:
	.long	0xb5bfbe8e                      # float -1.42860677E-6
.LCPI0_4:
	.long	0x3950eb8a                      # float 1.99241709E-4
.LCPI0_5:
	.long	0x3ab6d3ab                      # float 0.001394858
.LCPI0_6:
	.long	0x3c08882e                      # float 0.00833324901
.LCPI0_7:
	.long	0x3d2aaa32                      # float 0.0416662171
.LCPI0_8:
	.long	0x3e2aaaab                      # float 0.166666672
.LCPI0_9:
	.long	0x3f000000                      # float 0.5
.LCPI0_10:
	.long	0x3f800000                      # float 1
.LCPI0_11:
	.long	0x42b17218                      # float 88.7228394
.LCPI0_12:
	.long	0xc2cff1b4                      # float -103.972076
.LCPI0_13:
	.long	0xc2aeac50                      # float -87.3365478
.LCPI0_14:
	.long	0x33800000                      # float 5.96046448E-8
.LCPI0_15:
	.long	128                             # 0x80
.LCPI0_16:
	.long	127                             # 0x7f
.LCPI0_17:
	.long	151                             # 0x97
.LCPI0_18:
	.long	0x7f800000                      # float +Inf
.LCPI0_41:
	.long	0xbf800000                      # float -1
	.section	.rodata.cst8,"aM",@progbits,8
	.p2align	3, 0x0
.LCPI0_19:
	.quad	0x8000000000000000              # double -0
.LCPI0_21:
	.quad	0x7ff0000000000000              # double +Inf
.LCPI0_22:
	.quad	0x3fee0fabfbc702a3              # double 0.9394130628134757
.LCPI0_23:
	.quad	0x3ff1082b577d34ee              # double 1.0644944589178595
.LCPI0_24:
	.quad	0xbff0000000000000              # double -1
.LCPI0_25:
	.quad	0x4000000000000000              # double 2
.LCPI0_26:
	.quad	0x3ff0000000000000              # double 1
.LCPI0_27:
	.quad	0x3f3c8034c85dfff0              # double 4.3488777770761457E-4
.LCPI0_28:
	.quad	0x3f62492307f1519f              # double 0.0022321399879194482
.LCPI0_29:
	.quad	0x3f89999999bac6d4              # double 0.012500000003771751
.LCPI0_30:
	.quad	0x3fb55555555554e6              # double 0.083333333333331788
.LCPI0_31:
	.quad	0x4350000000000000              # double 18014398509481984
.LCPI0_32:
	.quad	0x42c0000000000000              # double 35184372088832
.LCPI0_33:
	.quad	0xc2c0000000000000              # double -35184372088832
.LCPI0_34:
	.quad	0x4060000000000000              # double 128
.LCPI0_35:
	.quad	0x3fe62e42fefa4000              # double 0.6931471805601177
.LCPI0_36:
	.quad	0x3f8999a0bc712416              # double 0.012500053168098584
.LCPI0_37:
	.quad	0x3fb5555555550286              # double 0.083333333333039133
.LCPI0_38:
	.quad	0xbd48432a1b0e2634              # double -1.7239444525614835E-13
.LCPI0_39:
	.quad	0xfff0000000000000              # double -Inf
.LCPI0_40:
	.quad	0x7ff8000000000000              # double NaN
	.section	.rodata.cst32,"aM",@progbits,32
	.p2align	5, 0x0
.LCPI0_20:
	.quad	0x0000000000000000              # double 0
	.quad	0x8000000000000000              # double -0
	.quad	0x8000000000000000              # double -0
	.quad	0x8000000000000000              # double -0
	.section	.ltext,"axl",@progbits
	.globl	"julia_fused_softmax_cross_entropy!_4703"
	.p2align	4, 0x90
	.type	"julia_fused_softmax_cross_entropy!_4703",@function
"julia_fused_softmax_cross_entropy!_4703": # @"julia_fused_softmax_cross_entropy!_4703"
; Function Signature: fused_softmax_cross_entropy!(Array{Float32, 2}, Array{Float32, 2}, Array{Int32, 1})
# %bb.0:                                # %top
	#DEBUG_VALUE: fused_softmax_cross_entropy!:gradient_buffer <- [$rdi+0]
	#DEBUG_VALUE: fused_softmax_cross_entropy!:logits <- [$rsi+0]
	#DEBUG_VALUE: fused_softmax_cross_entropy!:targets <- [$rdx+0]
	push	rbp
	mov	rbp, rsp
	push	r15
	push	r14
	push	r13
	push	r12
	push	rbx
	sub	rsp, 248
	vpxor	xmm0, xmm0, xmm0
	vmovdqa	xmmword ptr [rbp - 96], xmm0
	mov	qword ptr [rbp - 80], 0
	#APP
	mov	rax, qword ptr fs:[0]
	#NO_APP
	mov	r14, qword ptr [rax - 8]
	mov	qword ptr [rbp - 96], 4
	mov	rax, qword ptr [r14]
	mov	qword ptr [rbp - 88], rax
	lea	rax, [rbp - 96]
	mov	qword ptr [r14], rax
	mov	rax, qword ptr [rsi + 16]
	test	rax, rax
	jle	.LBB0_90
# %bb.1:                                # %L6
	mov	r9, qword ptr [rsi + 24]
	test	r9, r9
	jle	.LBB0_89
# %bb.2:                                # %L9
	cmp	qword ptr [rdi + 16], rax
	jne	.LBB0_88
# %bb.3:                                # %L9
	cmp	qword ptr [rdi + 24], r9
	jne	.LBB0_88
# %bb.4:                                # %L28
	cmp	qword ptr [rdx + 16], r9
	jne	.LBB0_87
# %bb.5:                                # %L68
	mov	rcx, qword ptr [rdx]
	mov	qword ptr [rbp - 168], rcx      # 8-byte Spill
	movsxd	rcx, dword ptr [rcx]
	test	rcx, rcx
	js	.LBB0_11
# %bb.6:                                # %L68
	cmp	rax, rcx
	jle	.LBB0_11
# %bb.7:                                # %L81.lr.ph
	mov	ecx, 1
	.p2align	4, 0x90
.LBB0_8:                                # %L81
                                        # =>This Inner Loop Header: Depth=1
	cmp	r9, rcx
	je	.LBB0_12
# %bb.9:                                # %L110
                                        #   in Loop: Header=BB0_8 Depth=1
	mov	rdx, qword ptr [rbp - 168]      # 8-byte Reload
	movsxd	rdx, dword ptr [rdx + 4*rcx]
	test	rdx, rdx
	js	.LBB0_11
# %bb.10:                               # %L110
                                        #   in Loop: Header=BB0_8 Depth=1
	inc	rcx
	cmp	rax, rdx
	jg	.LBB0_8
.LBB0_11:                               # %L1116
	movabs	rdi, offset ".Ljl_global#4722.jit"
	movabs	rax, offset j_ArgumentError_4706
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 80], rax
	mov	rdi, qword ptr [r14 + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 138020090972368
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 80], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_12:                               # %L122
	mov	rcx, r9
	imul	rcx, rax
	test	rcx, rcx
	mov	qword ptr [rbp - 136], r14      # 8-byte Spill
	mov	qword ptr [rbp - 144], r9       # 8-byte Spill
	je	.LBB0_13
# %bb.14:                               # %L155
	mov	rdx, qword ptr [rdi + 8]
	mov	rdx, qword ptr [rdx + 8]
	mov	r8, qword ptr [rsi + 8]
	cmp	rdx, qword ptr [r8 + 8]
	je	.LBB0_91
# %bb.15:                               # %L160
	mov	r15, qword ptr [rsi]
	test	rcx, rcx
	jle	.LBB0_23
# %bb.16:                               # %L172.preheader
	cmp	rcx, 32
	jae	.LBB0_18
# %bb.17:
	mov	sil, 1
	xor	edx, edx
	jmp	.LBB0_21
.LBB0_13:                               # %L122.L240.preheader.split_crit_edge
	mov	r15, qword ptr [rsi]
	jmp	.LBB0_23
.LBB0_18:                               # %vector.ph
	mov	rdx, rcx
	movabs	rsi, 9223372036854775776
	and	rdx, rsi
	movabs	rsi, offset .LCPI0_0
	vmovdqa	xmm0, xmmword ptr [rsi]
	xor	esi, esi
	vxorps	xmm1, xmm1, xmm1
	vmovdqa	xmm2, xmm0
	vmovdqa	xmm3, xmm0
	vmovdqa	xmm4, xmm0
	.p2align	4, 0x90
.LBB0_19:                               # %vector.body
                                        # =>This Inner Loop Header: Depth=1
	vmovups	ymm5, ymmword ptr [r15 + 4*rsi]
	vmovups	ymm6, ymmword ptr [r15 + 4*rsi + 32]
	vmovups	ymm7, ymmword ptr [r15 + 4*rsi + 64]
	vmovups	ymm8, ymmword ptr [r15 + 4*rsi + 96]
	vsubps	ymm5, ymm5, ymm5
	vsubps	ymm6, ymm6, ymm6
	vsubps	ymm7, ymm7, ymm7
	vsubps	ymm8, ymm8, ymm8
	vcmpordps	ymm5, ymm5, ymm1
	vextractf128	xmm9, ymm5, 1
	vpackssdw	xmm5, xmm5, xmm9
	vpand	xmm0, xmm0, xmm5
	vcmpordps	ymm5, ymm6, ymm1
	vextractf128	xmm6, ymm5, 1
	vpackssdw	xmm5, xmm5, xmm6
	vpand	xmm2, xmm2, xmm5
	vcmpordps	ymm5, ymm7, ymm1
	vextractf128	xmm6, ymm5, 1
	vpackssdw	xmm5, xmm5, xmm6
	vpand	xmm3, xmm3, xmm5
	vcmpordps	ymm5, ymm8, ymm1
	vextractf128	xmm6, ymm5, 1
	vpackssdw	xmm5, xmm5, xmm6
	vpand	xmm4, xmm4, xmm5
	add	rsi, 32
	cmp	rdx, rsi
	jne	.LBB0_19
# %bb.20:                               # %middle.block
	vpand	xmm0, xmm2, xmm0
	vpand	xmm0, xmm3, xmm0
	vpand	xmm0, xmm4, xmm0
	vpsllw	xmm0, xmm0, 15
	vpacksswb	xmm0, xmm0, xmm0
	vpmovmskb	esi, xmm0
	cmp	sil, -1
	sete	sil
	cmp	rcx, rdx
	je	.LBB0_22
	.p2align	4, 0x90
.LBB0_21:                               # %L176
                                        # =>This Inner Loop Header: Depth=1
	vmovss	xmm0, dword ptr [r15 + 4*rdx]   # xmm0 = mem[0],zero,zero,zero
	vsubss	xmm0, xmm0, xmm0
	vucomiss	xmm0, xmm0
	setnp	r8b
	and	sil, r8b
	inc	rdx
	cmp	rcx, rdx
	jne	.LBB0_21
.LBB0_22:                               # %L222
	test	sil, sil
	je	.LBB0_86
.LBB0_23:                               # %L240.preheader.split
	cmp	rax, 2
	mov	r9d, 1
	cmovge	r9, rax
	mov	r10, qword ptr [rdi]
	lea	rdx, [r10 + 4*rcx]
	mov	qword ptr [rbp - 256], rdx      # 8-byte Spill
	lea	rcx, [r15 + 4*rcx]
	mov	qword ptr [rbp - 248], rcx      # 8-byte Spill
	lea	rcx, [r9 - 1]
	mov	qword ptr [rbp - 224], rcx      # 8-byte Spill
	mov	rsi, rcx
	and	rsi, -32
	inc	r9
	movabs	rcx, 9223372036854775800
	and	rcx, rax
	mov	qword ptr [rbp - 216], rcx      # 8-byte Spill
	movabs	r13, 9223372036854775792
	and	r13, rax
	mov	r14, rax
	movabs	rcx, 9223372036854775776
	and	r14, rcx
	movabs	rcx, offset .LCPI0_1
	vmovss	xmm3, dword ptr [rcx]           # xmm3 = mem[0],zero,zero,zero
	movabs	rcx, offset .LCPI0_2
	vmovss	xmm4, dword ptr [rcx]           # xmm4 = mem[0],zero,zero,zero
	movabs	rcx, offset .LCPI0_3
	vmovss	xmm6, dword ptr [rcx]           # xmm6 = mem[0],zero,zero,zero
	movabs	rcx, offset .LCPI0_4
	vmovss	xmm5, dword ptr [rcx]           # xmm5 = mem[0],zero,zero,zero
	movabs	rcx, offset .LCPI0_5
	vmovss	xmm0, dword ptr [rcx]           # xmm0 = mem[0],zero,zero,zero
	vmovss	dword ptr [rbp - 128], xmm0     # 4-byte Spill
	movabs	rcx, offset .LCPI0_6
	vmovss	xmm7, dword ptr [rcx]           # xmm7 = mem[0],zero,zero,zero
	movabs	rcx, offset .LCPI0_7
	vmovss	xmm8, dword ptr [rcx]           # xmm8 = mem[0],zero,zero,zero
	movabs	rcx, offset .LCPI0_8
	vmovss	xmm9, dword ptr [rcx]           # xmm9 = mem[0],zero,zero,zero
	movabs	rcx, offset .LCPI0_9
	vmovss	xmm10, dword ptr [rcx]          # xmm10 = mem[0],zero,zero,zero
	movabs	rdx, offset .LCPI0_10
	vmovss	xmm0, dword ptr [rdx]           # xmm0 = mem[0],zero,zero,zero
	vmovss	dword ptr [rbp - 124], xmm0     # 4-byte Spill
	movabs	rcx, offset .LCPI0_18
	vmovss	xmm11, dword ptr [rcx]          # xmm11 = mem[0],zero,zero,zero
	movabs	r8, 2305843009213693952
	and	r8, rax
	mov	qword ptr [rbp - 232], r8       # 8-byte Spill
	vxorps	xmm1, xmm1, xmm1
	mov	r12d, 1
	lea	r8, [r15 - 4]
	mov	qword ptr [rbp - 176], r8       # 8-byte Spill
	lea	r8, [r15 + 100]
	mov	qword ptr [rbp - 152], r8       # 8-byte Spill
	lea	r8, [4*rax]
	mov	qword ptr [rbp - 264], r8       # 8-byte Spill
	mov	r8, r15
	mov	qword ptr [rbp - 160], r10      # 8-byte Spill
	mov	qword ptr [rbp - 120], rsi      # 8-byte Spill
	vmovss	dword ptr [rbp - 52], xmm3      # 4-byte Spill
	vmovss	dword ptr [rbp - 48], xmm4      # 4-byte Spill
	vmovss	dword ptr [rbp - 44], xmm6      # 4-byte Spill
	mov	qword ptr [rbp - 104], r15      # 8-byte Spill
	mov	qword ptr [rbp - 208], r9       # 8-byte Spill
	mov	qword ptr [rbp - 200], r13      # 8-byte Spill
	mov	qword ptr [rbp - 192], r14      # 8-byte Spill
	mov	qword ptr [rbp - 184], rax      # 8-byte Spill
	jmp	.LBB0_24
	.p2align	4, 0x90
.LBB0_84:                               # %L1021
                                        #   in Loop: Header=BB0_24 Depth=1
	vsubss	xmm0, xmm0, xmm14
	vcvtss2sd	xmm0, xmm0, xmm0
	vsubsd	xmm0, xmm15, xmm0
	vmovsd	xmm1, qword ptr [rbp - 280]     # 8-byte Reload
                                        # xmm1 = mem[0],zero
	vaddsd	xmm1, xmm1, xmm0
	mov	rsi, qword ptr [rbp - 160]      # 8-byte Reload
	vmovss	xmm0, dword ptr [rsi + 4*r11]   # xmm0 = mem[0],zero,zero,zero
	movabs	r8, offset .LCPI0_41
	vaddss	xmm0, xmm0, dword ptr [r8]
	vmovss	dword ptr [rsi + 4*r11], xmm0
	lea	rsi, [r12 + 1]
	mov	r11, qword ptr [rbp - 264]      # 8-byte Reload
	add	qword ptr [rbp - 152], r11      # 8-byte Folded Spill
	add	qword ptr [rbp - 176], r11      # 8-byte Folded Spill
	add	r10, r11
	mov	r8, qword ptr [rbp - 64]        # 8-byte Reload
	add	r8, r11
	cmp	r12, qword ptr [rbp - 144]      # 8-byte Folded Reload
	mov	r12, rsi
	mov	rsi, qword ptr [rbp - 120]      # 8-byte Reload
	je	.LBB0_85
.LBB0_24:                               # %L240
                                        # =>This Loop Header: Depth=1
                                        #     Child Loop BB0_29 Depth 2
                                        #     Child Loop BB0_40 Depth 2
                                        #     Child Loop BB0_50 Depth 2
                                        #     Child Loop BB0_52 Depth 2
                                        #     Child Loop BB0_63 Depth 2
                                        #     Child Loop BB0_65 Depth 2
                                        #     Child Loop BB0_81 Depth 2
                                        #     Child Loop BB0_83 Depth 2
	mov	qword ptr [rbp - 64], r8        # 8-byte Spill
	movabs	r8, 4611686018427387903
	mov	qword ptr [rbp - 112], r12      # 8-byte Spill
	lea	r11, [r12 + r8]
	imul	r11, rax
	vmovss	xmm14, dword ptr [r15 + 4*r11]  # xmm14 = mem[0],zero,zero,zero
	cmp	rax, 1
	vmovsd	qword ptr [rbp - 280], xmm1     # 8-byte Spill
	jne	.LBB0_26
# %bb.25:                               #   in Loop: Header=BB0_24 Depth=1
	movabs	rdi, offset .LCPI0_11
.LBB0_44:                               # %L411
                                        #   in Loop: Header=BB0_24 Depth=1
	mov	rsi, qword ptr [rbp - 168]      # 8-byte Reload
	mov	r8, qword ptr [rbp - 112]       # 8-byte Reload
	movsxd	rsi, dword ptr [rsi + 4*r8 - 4]
	mov	qword ptr [rbp - 272], rsi      # 8-byte Spill
	cmp	rax, 8
	jae	.LBB0_46
# %bb.45:                               #   in Loop: Header=BB0_24 Depth=1
	xor	r12d, r12d
	movabs	rsi, offset .LCPI0_12
	mov	r8, qword ptr [rbp - 64]        # 8-byte Reload
	jmp	.LBB0_52
	.p2align	4, 0x90
.LBB0_26:                               # %L321.preheader
                                        #   in Loop: Header=BB0_24 Depth=1
	mov	r12d, 2
	cmp	rax, 33
	jge	.LBB0_28
# %bb.27:                               #   in Loop: Header=BB0_24 Depth=1
	movabs	rdi, offset .LCPI0_11
	jmp	.LBB0_40
	.p2align	4, 0x90
.LBB0_46:                               # %vector.memcheck
                                        #   in Loop: Header=BB0_24 Depth=1
	mov	rsi, qword ptr [rbp - 248]      # 8-byte Reload
	cmp	qword ptr [rbp - 160], rsi      # 8-byte Folded Reload
	setb	sil
	mov	r8, qword ptr [rbp - 256]       # 8-byte Reload
	cmp	qword ptr [rbp - 104], r8       # 8-byte Folded Reload
	setb	r8b
	test	sil, r8b
	jne	.LBB0_47
# %bb.48:                               # %vector.memcheck
                                        #   in Loop: Header=BB0_24 Depth=1
	mov	r12d, 0
	cmp	qword ptr [rbp - 232], 0        # 8-byte Folded Reload
	movabs	rsi, offset .LCPI0_12
	mov	r8, qword ptr [rbp - 64]        # 8-byte Reload
	jne	.LBB0_52
# %bb.49:                               # %vector.ph565
                                        #   in Loop: Header=BB0_24 Depth=1
	mov	qword ptr [rbp - 240], r11      # 8-byte Spill
	movabs	rsi, 9223372036854775776
	lea	r12, [rsi + 24]
	and	r12, rax
	vbroadcastss	ymm0, xmm14
	xor	r8d, r8d
	mov	rsi, qword ptr [rbp - 216]      # 8-byte Reload
	movabs	r9, offset .LCPI0_2
	movabs	rbx, offset .LCPI0_3
	movabs	r14, offset .LCPI0_5
	movabs	rdi, offset .LCPI0_7
	movabs	r11, offset .LCPI0_6
	mov	rax, rcx
	mov	rcx, rdx
	movabs	rdx, offset .LCPI0_9
	movabs	r13, offset .LCPI0_1
	.p2align	4, 0x90
.LBB0_50:                               # %vector.body570
                                        #   Parent Loop BB0_24 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	mov	r15, qword ptr [rbp - 64]       # 8-byte Reload
	vmovups	ymm1, ymmword ptr [r15 + 4*r8]
	vsubps	ymm15, ymm1, ymm0
	vbroadcastss	ymm1, dword ptr [r13]
	vmulps	ymm1, ymm15, ymm1
	vroundps	ymm2, ymm1, 4
	vcvttps2dq	ymm1, ymm2
	vbroadcastss	ymm12, dword ptr [r9]
	vfmadd213ps	ymm12, ymm2, ymm15      # ymm12 = (ymm2 * ymm12) + ymm15
	vbroadcastss	ymm13, dword ptr [rbx]
	vfmadd213ps	ymm13, ymm2, ymm12      # ymm13 = (ymm2 * ymm13) + ymm12
	movabs	r15, offset .LCPI0_4
	vbroadcastss	ymm2, dword ptr [r15]
	vbroadcastss	ymm12, dword ptr [r14]
	vfmadd231ps	ymm12, ymm13, ymm2      # ymm12 = (ymm13 * ymm2) + ymm12
	vbroadcastss	ymm2, dword ptr [r11]
	vfmadd231ps	ymm2, ymm13, ymm12      # ymm2 = (ymm13 * ymm12) + ymm2
	vbroadcastss	ymm12, dword ptr [rdi]
	vfmadd231ps	ymm12, ymm13, ymm2      # ymm12 = (ymm13 * ymm2) + ymm12
	movabs	r15, offset .LCPI0_8
	vbroadcastss	ymm2, dword ptr [r15]
	vfmadd231ps	ymm2, ymm13, ymm12      # ymm2 = (ymm13 * ymm12) + ymm2
	vbroadcastss	ymm12, dword ptr [rdx]
	vfmadd231ps	ymm12, ymm13, ymm2      # ymm12 = (ymm13 * ymm2) + ymm12
	vbroadcastss	ymm2, dword ptr [rcx]
	vfmadd213ps	ymm12, ymm13, ymm2      # ymm12 = (ymm13 * ymm12) + ymm2
	vfmadd213ps	ymm12, ymm13, ymm2      # ymm12 = (ymm13 * ymm12) + ymm2
	movabs	r15, offset .LCPI0_13
	vbroadcastss	ymm2, dword ptr [r15]
	vcmpnleps	ymm2, ymm15, ymm2
	movabs	r15, offset .LCPI0_14
	vbroadcastss	ymm13, dword ptr [r15]
	vmulps	ymm13, ymm12, ymm13
	vblendvps	ymm12, ymm13, ymm12, ymm2
	movabs	r15, offset .LCPI0_15
	vpbroadcastd	ymm13, dword ptr [r15]
	vaddps	ymm3, ymm12, ymm12
	vpcmpeqd	ymm13, ymm13, ymm1
	vblendvps	ymm3, ymm12, ymm3, ymm13
	movabs	r15, offset .LCPI0_11
	vbroadcastss	ymm12, dword ptr [r15]
	movabs	r15, offset .LCPI0_16
	vbroadcastss	ymm4, dword ptr [r15]
	movabs	r15, offset .LCPI0_17
	vbroadcastss	ymm6, dword ptr [r15]
	vblendvps	ymm2, ymm6, ymm4, ymm2
	vcmpnltps	ymm4, ymm12, ymm15
	movabs	r15, offset .LCPI0_12
	vbroadcastss	ymm6, dword ptr [r15]
	vpaddd	ymm1, ymm1, ymm2
	vpaddd	ymm1, ymm13, ymm1
	vpslld	ymm1, ymm1, 23
	vmulps	ymm1, ymm3, ymm1
	vcmpnltps	ymm2, ymm15, ymm6
	vandps	ymm1, ymm2, ymm1
	vbroadcastss	ymm2, dword ptr [rax]
	vblendvps	ymm1, ymm2, ymm1, ymm4
	vmovups	ymmword ptr [r10 + 4*r8], ymm1
	add	r8, 8
	cmp	rsi, r8
	jne	.LBB0_50
# %bb.51:                               # %middle.block562
                                        #   in Loop: Header=BB0_24 Depth=1
	mov	rsi, qword ptr [rbp - 184]      # 8-byte Reload
	cmp	rsi, r12
	vmovss	xmm3, dword ptr [rbp - 52]      # 4-byte Reload
                                        # xmm3 = mem[0],zero,zero,zero
	mov	r9, qword ptr [rbp - 208]       # 8-byte Reload
	vmovss	xmm4, dword ptr [rbp - 48]      # 4-byte Reload
                                        # xmm4 = mem[0],zero,zero,zero
	vmovss	xmm6, dword ptr [rbp - 44]      # 4-byte Reload
                                        # xmm6 = mem[0],zero,zero,zero
	mov	r13, qword ptr [rbp - 200]      # 8-byte Reload
	mov	r14, qword ptr [rbp - 192]      # 8-byte Reload
	mov	rdx, rcx
	mov	rcx, rax
	mov	rax, rsi
	movabs	rdi, offset .LCPI0_11
	movabs	rsi, offset .LCPI0_12
	mov	r8, qword ptr [rbp - 64]        # 8-byte Reload
	mov	r11, qword ptr [rbp - 240]      # 8-byte Reload
	jne	.LBB0_52
	.p2align	4, 0x90
.LBB0_60:                               # %L588.preheader
                                        #   in Loop: Header=BB0_24 Depth=1
	cmp	rax, 16
	jae	.LBB0_62
# %bb.61:                               #   in Loop: Header=BB0_24 Depth=1
	vxorps	xmm0, xmm0, xmm0
	xor	r12d, r12d
	jmp	.LBB0_65
	.p2align	4, 0x90
.LBB0_62:                               # %vector.ph540
                                        #   in Loop: Header=BB0_24 Depth=1
	movabs	rsi, 9223372036854775776
	lea	r12, [rsi + 16]
	and	r12, rax
	movabs	rsi, offset .LCPI0_19
	vbroadcastsd	ymm13, qword ptr [rsi]
	movabs	rsi, offset .LCPI0_20
	vmovapd	ymm1, ymmword ptr [rsi]
	xor	r8d, r8d
	vmovapd	ymm15, ymm13
	vmovapd	ymm0, ymm13
	.p2align	4, 0x90
.LBB0_63:                               # %vector.body545
                                        #   Parent Loop BB0_24 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vcvtps2pd	ymm2, xmmword ptr [r10 + 4*r8]
	vaddpd	ymm1, ymm1, ymm2
	vcvtps2pd	ymm2, xmmword ptr [r10 + 4*r8 + 16]
	vaddpd	ymm13, ymm13, ymm2
	vcvtps2pd	ymm2, xmmword ptr [r10 + 4*r8 + 32]
	vaddpd	ymm15, ymm15, ymm2
	vcvtps2pd	ymm2, xmmword ptr [r10 + 4*r8 + 48]
	vaddpd	ymm0, ymm0, ymm2
	add	r8, 16
	cmp	r13, r8
	jne	.LBB0_63
# %bb.64:                               # %middle.block537
                                        #   in Loop: Header=BB0_24 Depth=1
	vaddpd	ymm1, ymm13, ymm1
	vaddpd	ymm1, ymm15, ymm1
	vaddpd	ymm0, ymm0, ymm1
	vextractf128	xmm1, ymm0, 1
	vaddpd	xmm0, xmm0, xmm1
	vshufpd	xmm1, xmm0, xmm0, 1             # xmm1 = xmm0[1,0]
	vaddsd	xmm0, xmm0, xmm1
	cmp	rax, r12
	je	.LBB0_66
	.p2align	4, 0x90
.LBB0_65:                               # %L588
                                        #   Parent Loop BB0_24 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmovss	xmm1, dword ptr [r10 + 4*r12]   # xmm1 = mem[0],zero,zero,zero
	vcvtss2sd	xmm1, xmm1, xmm1
	vaddsd	xmm0, xmm0, xmm1
	inc	r12
	cmp	rax, r12
	jne	.LBB0_65
.LBB0_66:                               # %L636
                                        #   in Loop: Header=BB0_24 Depth=1
	vxorpd	xmm1, xmm1, xmm1
	vucomisd	xmm0, xmm1
	ja	.LBB0_67
# %bb.74:                               # %L771
                                        #   in Loop: Header=BB0_24 Depth=1
	mov	r15, qword ptr [rbp - 104]      # 8-byte Reload
	mov	r12, qword ptr [rbp - 112]      # 8-byte Reload
	jne	.LBB0_76
	jnp	.LBB0_75
.LBB0_76:                               # %L774
                                        #   in Loop: Header=BB0_24 Depth=1
	vucomisd	xmm0, xmm0
	jnp	.LBB0_92
# %bb.77:                               #   in Loop: Header=BB0_24 Depth=1
	movabs	rsi, offset .LCPI0_40
	vmovsd	xmm15, qword ptr [rsi]          # xmm15 = mem[0],zero
	vmovapd	xmm1, xmm0
	jmp	.LBB0_78
	.p2align	4, 0x90
.LBB0_67:                               # %L639
                                        #   in Loop: Header=BB0_24 Depth=1
	movabs	rsi, offset .LCPI0_21
	vmovsd	xmm1, qword ptr [rsi]           # xmm1 = mem[0],zero
	vucomisd	xmm0, xmm1
	vmovapd	xmm15, xmm1
	mov	r15, qword ptr [rbp - 104]      # 8-byte Reload
	mov	r12, qword ptr [rbp - 112]      # 8-byte Reload
	jae	.LBB0_78
# %bb.68:                               # %L642
                                        #   in Loop: Header=BB0_24 Depth=1
	movabs	rsi, offset .LCPI0_22
	vucomisd	xmm0, qword ptr [rsi]
	jbe	.LBB0_71
# %bb.69:                               # %L642
                                        #   in Loop: Header=BB0_24 Depth=1
	movabs	rsi, offset .LCPI0_23
	vmovsd	xmm1, qword ptr [rsi]           # xmm1 = mem[0],zero
	vucomisd	xmm1, xmm0
	jbe	.LBB0_71
# %bb.70:                               # %L687
                                        #   in Loop: Header=BB0_24 Depth=1
	movabs	rsi, offset .LCPI0_24
	vaddsd	xmm1, xmm0, qword ptr [rsi]
	movabs	rsi, offset .LCPI0_25
	vaddsd	xmm2, xmm1, qword ptr [rsi]
	movabs	rsi, offset .LCPI0_26
	vmovsd	xmm3, qword ptr [rsi]           # xmm3 = mem[0],zero
	vdivsd	xmm2, xmm3, xmm2
	vaddsd	xmm3, xmm1, xmm1
	vmulsd	xmm3, xmm3, xmm2
	vmulsd	xmm4, xmm3, xmm3
	movabs	rsi, offset .LCPI0_27
	vmovsd	xmm6, qword ptr [rsi]           # xmm6 = mem[0],zero
	movabs	rsi, offset .LCPI0_28
	vfmadd213sd	xmm6, xmm4, qword ptr [rsi] # xmm6 = (xmm4 * xmm6) + mem
	movabs	rsi, offset .LCPI0_29
	vfmadd213sd	xmm6, xmm4, qword ptr [rsi] # xmm6 = (xmm4 * xmm6) + mem
	movabs	rsi, offset .LCPI0_30
	vfmadd213sd	xmm6, xmm4, qword ptr [rsi] # xmm6 = (xmm4 * xmm6) + mem
	vmulsd	xmm4, xmm3, xmm4
	vmulsd	xmm4, xmm4, xmm6
	vsubsd	xmm6, xmm1, xmm3
	vaddsd	xmm6, xmm6, xmm6
	vfnmadd231sd	xmm6, xmm3, xmm1        # xmm6 = -(xmm3 * xmm1) + xmm6
	vfmadd213sd	xmm6, xmm2, xmm4        # xmm6 = (xmm2 * xmm6) + xmm4
	vmovss	xmm4, dword ptr [rbp - 48]      # 4-byte Reload
                                        # xmm4 = mem[0],zero,zero,zero
	vxorpd	xmm1, xmm1, xmm1
	vfmadd231sd	xmm6, xmm3, xmm1        # xmm6 = (xmm3 * xmm1) + xmm6
	vaddsd	xmm15, xmm3, xmm6
	vmovss	xmm6, dword ptr [rbp - 44]      # 4-byte Reload
                                        # xmm6 = mem[0],zero,zero,zero
	vmovss	xmm3, dword ptr [rbp - 52]      # 4-byte Reload
                                        # xmm3 = mem[0],zero,zero,zero
	vmovapd	xmm1, xmm0
	jmp	.LBB0_78
	.p2align	4, 0x90
.LBB0_28:                               # %vector.ph580
                                        #   in Loop: Header=BB0_24 Depth=1
	lea	r12, [rsi + 2]
	vbroadcastss	ymm14, xmm14
	xor	r8d, r8d
	vmovaps	ymm1, ymm14
	vmovaps	ymm15, ymm14
	vmovaps	ymm0, ymm14
	mov	r15, qword ptr [rbp - 152]      # 8-byte Reload
	.p2align	4, 0x90
.LBB0_29:                               # %vector.body585
                                        #   Parent Loop BB0_24 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmovups	ymm12, ymmword ptr [r15 + 4*r8 - 96]
	vblendvps	ymm13, ymm12, ymm14, ymm12
	vmovups	ymm2, ymmword ptr [r15 + 4*r8 - 64]
	vblendvps	ymm12, ymm14, ymm12, ymm12
	vmaxps	ymm13, ymm12, ymm13
	vcmpunordps	ymm14, ymm12, ymm12
	vblendvps	ymm14, ymm13, ymm12, ymm14
	vblendvps	ymm12, ymm2, ymm1, ymm2
	vmovups	ymm13, ymmword ptr [r15 + 4*r8 - 32]
	vblendvps	ymm1, ymm1, ymm2, ymm2
	vmaxps	ymm2, ymm1, ymm12
	vcmpunordps	ymm12, ymm1, ymm1
	vblendvps	ymm1, ymm2, ymm1, ymm12
	vblendvps	ymm2, ymm13, ymm15, ymm13
	vmovups	ymm12, ymmword ptr [r15 + 4*r8]
	vblendvps	ymm13, ymm15, ymm13, ymm13
	vmaxps	ymm2, ymm13, ymm2
	vcmpunordps	ymm15, ymm13, ymm13
	vblendvps	ymm15, ymm2, ymm13, ymm15
	vblendvps	ymm2, ymm12, ymm0, ymm12
	vblendvps	ymm0, ymm0, ymm12, ymm12
	vmaxps	ymm2, ymm0, ymm2
	vcmpunordps	ymm12, ymm0, ymm0
	vblendvps	ymm0, ymm2, ymm0, ymm12
	add	r8, 32
	cmp	rsi, r8
	jne	.LBB0_29
# %bb.30:                               # %middle.block577
                                        #   in Loop: Header=BB0_24 Depth=1
	vblendvps	ymm2, ymm14, ymm1, ymm14
	vblendvps	ymm1, ymm1, ymm14, ymm14
	vmaxps	ymm2, ymm1, ymm2
	vcmpunordps	ymm12, ymm1, ymm1
	vblendvps	ymm1, ymm2, ymm1, ymm12
	vblendvps	ymm2, ymm1, ymm15, ymm1
	vblendvps	ymm1, ymm15, ymm1, ymm1
	vmaxps	ymm2, ymm1, ymm2
	vcmpunordps	ymm12, ymm1, ymm1
	vblendvps	ymm1, ymm2, ymm1, ymm12
	vblendvps	ymm2, ymm1, ymm0, ymm1
	vblendvps	ymm0, ymm0, ymm1, ymm1
	vmaxps	ymm1, ymm0, ymm2
	vcmpunordps	ymm2, ymm0, ymm0
	vblendvps	ymm0, ymm1, ymm0, ymm2
	vextractf128	xmm1, ymm0, 1
	vblendvps	xmm2, xmm0, xmm1, xmm0
	vblendvps	xmm0, xmm1, xmm0, xmm0
	vmaxps	xmm1, xmm0, xmm2
	vcmpunordps	xmm2, xmm0, xmm0
	vblendvps	xmm0, xmm1, xmm0, xmm2
	vmovshdup	xmm1, xmm0              # xmm1 = xmm0[1,1,3,3]
	vmovd	esi, xmm0
	test	esi, esi
	js	.LBB0_31
# %bb.32:                               # %middle.block577
                                        #   in Loop: Header=BB0_24 Depth=1
	vmovaps	xmm12, xmm0
	movabs	rdi, offset .LCPI0_11
	jmp	.LBB0_33
.LBB0_75:                               #   in Loop: Header=BB0_24 Depth=1
	movabs	rsi, offset .LCPI0_39
	vmovsd	xmm15, qword ptr [rsi]          # xmm15 = mem[0],zero
	vmovapd	xmm1, xmm0
	jmp	.LBB0_78
.LBB0_71:                               # %L706
                                        #   in Loop: Header=BB0_24 Depth=1
	vmovq	r12, xmm0
	mov	r8, r12
	shr	r8, 52
	and	r8, 2047
	jne	.LBB0_73
# %bb.72:                               # %L722
                                        #   in Loop: Header=BB0_24 Depth=1
	movabs	rsi, offset .LCPI0_31
	vmulsd	xmm1, xmm0, qword ptr [rsi]
	vmovq	r12, xmm1
	mov	r8, r12
	shr	r8, 52
	and	r8d, 2047
	add	r8, -54
.LBB0_73:                               # %L764
                                        #   in Loop: Header=BB0_24 Depth=1
	add	r8d, -1023
	mov	sil, 52
	bzhi	rsi, r12, rsi
	movabs	rbx, 4607182418800017408
	or	rsi, rbx
	vmovq	xmm1, rsi
	vcvtsi2sd	xmm2, xmm5, r8d
	movabs	rsi, offset .LCPI0_32
	vaddsd	xmm3, xmm1, qword ptr [rsi]
	movabs	rsi, offset .LCPI0_33
	vaddsd	xmm3, xmm3, qword ptr [rsi]
	movabs	rsi, offset .LCPI0_34
	vmulsd	xmm4, xmm3, qword ptr [rsi]
	vcvttsd2si	rsi, xmm4
	shl	rsi, 4
	movabs	r8, offset .LCPI0_35
	vmulsd	xmm4, xmm2, qword ptr [r8]
	movabs	r8, offset ".L_j_const#2"
	vaddsd	xmm4, xmm4, qword ptr [r8 + rsi - 2048]
	vxorps	xmm6, xmm6, xmm6
	vmulsd	xmm6, xmm4, xmm6
	vsubsd	xmm12, xmm1, xmm3
	vaddsd	xmm12, xmm12, xmm12
	vaddsd	xmm1, xmm3, xmm1
	vdivsd	xmm1, xmm12, xmm1
	vmulsd	xmm3, xmm1, xmm1
	vmulsd	xmm12, xmm1, xmm3
	movabs	rbx, offset .LCPI0_36
	vmovsd	xmm13, qword ptr [rbx]          # xmm13 = mem[0],zero
	movabs	rbx, offset .LCPI0_37
	vfmadd213sd	xmm13, xmm3, qword ptr [rbx] # xmm13 = (xmm3 * xmm13) + mem
	vmulsd	xmm3, xmm12, xmm13
	movabs	rbx, offset .LCPI0_38
	vmulsd	xmm2, xmm2, qword ptr [rbx]
	vaddsd	xmm2, xmm2, qword ptr [r8 + rsi - 2040]
	vaddsd	xmm2, xmm2, xmm3
	vaddsd	xmm1, xmm1, xmm2
	vaddsd	xmm1, xmm6, xmm1
	vaddsd	xmm15, xmm4, xmm1
	vmovapd	xmm1, xmm0
	mov	r15, qword ptr [rbp - 104]      # 8-byte Reload
	vmovss	xmm3, dword ptr [rbp - 52]      # 4-byte Reload
                                        # xmm3 = mem[0],zero,zero,zero
	vmovss	xmm4, dword ptr [rbp - 48]      # 4-byte Reload
                                        # xmm4 = mem[0],zero,zero,zero
	vmovss	xmm6, dword ptr [rbp - 44]      # 4-byte Reload
                                        # xmm6 = mem[0],zero,zero,zero
	mov	r12, qword ptr [rbp - 112]      # 8-byte Reload
	.p2align	4, 0x90
.LBB0_78:                               # %L861.preheader
                                        #   in Loop: Header=BB0_24 Depth=1
	add	r11, qword ptr [rbp - 272]      # 8-byte Folded Reload
	vmovss	xmm0, dword ptr [r15 + 4*r11]   # xmm0 = mem[0],zero,zero,zero
	movabs	rsi, offset .LCPI0_26
	vmovsd	xmm2, qword ptr [rsi]           # xmm2 = mem[0],zero
	vdivsd	xmm1, xmm2, xmm1
	vcvtsd2ss	xmm1, xmm1, xmm1
	cmp	rax, 32
	jae	.LBB0_80
# %bb.79:                               #   in Loop: Header=BB0_24 Depth=1
	xor	r8d, r8d
	jmp	.LBB0_83
	.p2align	4, 0x90
.LBB0_80:                               # %vector.ph525
                                        #   in Loop: Header=BB0_24 Depth=1
	vbroadcastss	ymm13, xmm1
	xor	r8d, r8d
	.p2align	4, 0x90
.LBB0_81:                               # %vector.body530
                                        #   Parent Loop BB0_24 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulps	ymm2, ymm13, ymmword ptr [r10 + 4*r8]
	vmulps	ymm3, ymm13, ymmword ptr [r10 + 4*r8 + 32]
	vmulps	ymm4, ymm13, ymmword ptr [r10 + 4*r8 + 64]
	vmulps	ymm6, ymm13, ymmword ptr [r10 + 4*r8 + 96]
	vmovups	ymmword ptr [r10 + 4*r8], ymm2
	vmovups	ymmword ptr [r10 + 4*r8 + 32], ymm3
	vmovups	ymmword ptr [r10 + 4*r8 + 64], ymm4
	vmovups	ymmword ptr [r10 + 4*r8 + 96], ymm6
	add	r8, 32
	cmp	r14, r8
	jne	.LBB0_81
# %bb.82:                               # %middle.block522
                                        #   in Loop: Header=BB0_24 Depth=1
	mov	r8, r14
	cmp	rax, r14
	vmovss	xmm3, dword ptr [rbp - 52]      # 4-byte Reload
                                        # xmm3 = mem[0],zero,zero,zero
	vmovss	xmm4, dword ptr [rbp - 48]      # 4-byte Reload
                                        # xmm4 = mem[0],zero,zero,zero
	vmovss	xmm6, dword ptr [rbp - 44]      # 4-byte Reload
                                        # xmm6 = mem[0],zero,zero,zero
	je	.LBB0_84
	.p2align	4, 0x90
.LBB0_83:                               # %L864
                                        #   Parent Loop BB0_24 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulss	xmm2, xmm1, dword ptr [r10 + 4*r8]
	vmovss	dword ptr [r10 + 4*r8], xmm2
	inc	r8
	cmp	rax, r8
	jne	.LBB0_83
	jmp	.LBB0_84
.LBB0_47:                               #   in Loop: Header=BB0_24 Depth=1
	xor	r12d, r12d
	movabs	rsi, offset .LCPI0_12
	mov	r8, qword ptr [rbp - 64]        # 8-byte Reload
	jmp	.LBB0_52
	.p2align	4, 0x90
.LBB0_58:                               # %L538
                                        #   in Loop: Header=BB0_52 Depth=2
	mov	sil, r15b
	sub	r8d, esi
	shl	r8d, 23
	vmovd	xmm1, r8d
	vmulss	xmm12, xmm0, xmm1
	movabs	rdi, offset .LCPI0_11
	movabs	rsi, offset .LCPI0_12
	mov	r8, qword ptr [rbp - 64]        # 8-byte Reload
.LBB0_59:                               # %L561
                                        #   in Loop: Header=BB0_52 Depth=2
	vmovss	dword ptr [r10 + 4*r12], xmm12
	inc	r12
	cmp	rax, r12
	je	.LBB0_60
.LBB0_52:                               # %L434
                                        #   Parent Loop BB0_24 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmovss	xmm0, dword ptr [r8 + 4*r12]    # xmm0 = mem[0],zero,zero,zero
	vsubss	xmm1, xmm0, xmm14
	vmulss	xmm0, xmm1, xmm3
	vroundss	xmm13, xmm0, xmm0, 4
	vmovaps	xmm15, xmm1
	vfmadd231ss	xmm15, xmm13, xmm4      # xmm15 = (xmm13 * xmm4) + xmm15
	vfmadd231ss	xmm15, xmm13, xmm6      # xmm15 = (xmm13 * xmm6) + xmm15
	vmovaps	xmm0, xmm5
	vfmadd213ss	xmm0, xmm15, dword ptr [rbp - 128] # 4-byte Folded Reload
                                        # xmm0 = (xmm15 * xmm0) + mem
	vfmadd213ss	xmm0, xmm15, xmm7       # xmm0 = (xmm15 * xmm0) + xmm7
	vfmadd213ss	xmm0, xmm15, xmm8       # xmm0 = (xmm15 * xmm0) + xmm8
	vfmadd213ss	xmm0, xmm15, xmm9       # xmm0 = (xmm15 * xmm0) + xmm9
	vfmadd213ss	xmm0, xmm15, xmm10      # xmm0 = (xmm15 * xmm0) + xmm10
	vucomiss	xmm1, dword ptr [rdi]
	vmovaps	xmm12, xmm11
	ja	.LBB0_59
# %bb.53:                               # %L494
                                        #   in Loop: Header=BB0_52 Depth=2
	vxorps	xmm12, xmm12, xmm12
	vmovss	xmm2, dword ptr [rsi]           # xmm2 = mem[0],zero,zero,zero
	vucomiss	xmm2, xmm1
	ja	.LBB0_59
# %bb.54:                               # %L538
                                        #   in Loop: Header=BB0_52 Depth=2
	vcvttss2si	r15d, xmm13
	vmovss	xmm2, dword ptr [rbp - 124]     # 4-byte Reload
                                        # xmm2 = mem[0],zero,zero,zero
	vfmadd213ss	xmm0, xmm15, xmm2       # xmm0 = (xmm15 * xmm0) + xmm2
	vfmadd213ss	xmm0, xmm15, xmm2       # xmm0 = (xmm15 * xmm0) + xmm2
	lea	r8d, [r15 + 151]
	lea	esi, [r15 + 127]
	movabs	rbx, offset .LCPI0_13
	vmovss	xmm2, dword ptr [rbx]           # xmm2 = mem[0],zero,zero,zero
	vucomiss	xmm2, xmm1
	jb	.LBB0_56
# %bb.55:                               # %L538
                                        #   in Loop: Header=BB0_52 Depth=2
	movabs	rbx, offset .LCPI0_14
	vmulss	xmm0, xmm0, dword ptr [rbx]
.LBB0_56:                               # %L538
                                        #   in Loop: Header=BB0_52 Depth=2
	cmovb	r8d, esi
	xor	esi, esi
	cmp	r15d, 128
	sete	r15b
	jne	.LBB0_58
# %bb.57:                               #   in Loop: Header=BB0_52 Depth=2
	vaddss	xmm0, xmm0, xmm0
	jmp	.LBB0_58
.LBB0_31:                               #   in Loop: Header=BB0_24 Depth=1
	vmovaps	xmm12, xmm1
	vmovaps	xmm1, xmm0
	movabs	rdi, offset .LCPI0_11
.LBB0_33:                               # %middle.block577
                                        #   in Loop: Header=BB0_24 Depth=1
	vmaxss	xmm2, xmm1, xmm12
	vcmpunordss	xmm12, xmm1, xmm1
	vblendvps	xmm12, xmm2, xmm1, xmm12
	vmovd	esi, xmm12
	vshufpd	xmm1, xmm0, xmm0, 1             # xmm1 = xmm0[1,0]
	test	esi, esi
	js	.LBB0_34
# %bb.35:                               # %middle.block577
                                        #   in Loop: Header=BB0_24 Depth=1
	vmovaps	xmm13, xmm12
	jmp	.LBB0_36
.LBB0_34:                               #   in Loop: Header=BB0_24 Depth=1
	vmovapd	xmm13, xmm1
	vmovaps	xmm1, xmm12
.LBB0_36:                               # %middle.block577
                                        #   in Loop: Header=BB0_24 Depth=1
	vmaxss	xmm2, xmm1, xmm13
	vcmpunordss	xmm12, xmm1, xmm1
	vblendvps	xmm1, xmm2, xmm1, xmm12
	vmovd	esi, xmm1
	vshufps	xmm0, xmm0, xmm0, 255           # xmm0 = xmm0[3,3,3,3]
	test	esi, esi
	js	.LBB0_37
# %bb.38:                               # %middle.block577
                                        #   in Loop: Header=BB0_24 Depth=1
	vmovaps	xmm12, xmm1
	mov	rsi, qword ptr [rbp - 120]      # 8-byte Reload
	jmp	.LBB0_39
.LBB0_37:                               #   in Loop: Header=BB0_24 Depth=1
	vmovaps	xmm12, xmm0
	vmovaps	xmm0, xmm1
	mov	rsi, qword ptr [rbp - 120]      # 8-byte Reload
.LBB0_39:                               # %middle.block577
                                        #   in Loop: Header=BB0_24 Depth=1
	vmaxss	xmm1, xmm0, xmm12
	vcmpunordss	xmm2, xmm0, xmm0
	vblendvps	xmm14, xmm1, xmm0, xmm2
	cmp	qword ptr [rbp - 224], rsi      # 8-byte Folded Reload
	je	.LBB0_44
	jmp	.LBB0_40
	.p2align	4, 0x90
.LBB0_42:                               # %L321
                                        #   in Loop: Header=BB0_40 Depth=2
	vmovdqa	xmm0, xmm1
.LBB0_43:                               # %L321
                                        #   in Loop: Header=BB0_40 Depth=2
	vmaxss	xmm0, xmm14, xmm0
	vcmpunordss	xmm1, xmm14, xmm14
	vblendvps	xmm14, xmm0, xmm14, xmm1
	inc	r12
	cmp	r9, r12
	je	.LBB0_44
.LBB0_40:                               # %L321
                                        #   Parent Loop BB0_24 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	mov	rsi, qword ptr [rbp - 176]      # 8-byte Reload
	vmovd	xmm1, dword ptr [rsi + 4*r12]   # xmm1 = mem[0],zero,zero,zero
	vmovd	esi, xmm1
	test	esi, esi
	jns	.LBB0_42
# %bb.41:                               #   in Loop: Header=BB0_40 Depth=2
	vmovaps	xmm0, xmm14
	vmovdqa	xmm14, xmm1
	jmp	.LBB0_43
.LBB0_85:                               # %L1108
	vcvtsi2sd	xmm0, xmm5, qword ptr [rbp - 144] # 8-byte Folded Reload
	vdivsd	xmm0, xmm1, xmm0
	mov	rax, qword ptr [rbp - 88]
	mov	rcx, qword ptr [rbp - 136]      # 8-byte Reload
	mov	qword ptr [rcx], rax
	add	rsp, 248
	pop	rbx
	pop	r12
	pop	r13
	pop	r14
	pop	r15
	pop	rbp
	vzeroupper
	ret
.LBB0_92:                               # %L777
	movabs	rdi, offset ".Ljl_sym#log#4719.jit"
	movabs	rax, offset j_throw_complex_domainerror_4718
	vzeroupper
	call	rax
.LBB0_90:                               # %L1128
	movabs	rdi, offset ".Ljl_global#4728.jit"
	movabs	rax, offset j_ArgumentError_4706
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 80], rax
	mov	rdi, qword ptr [r14 + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 138020090972368
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 80], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_89:                               # %L1125
	movabs	rdi, offset ".Ljl_global#4727.jit"
	movabs	rax, offset j_ArgumentError_4706
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 80], rax
	mov	rdi, qword ptr [r14 + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 138020090972368
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 80], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_88:                               # %L1122
	movabs	rdi, offset ".Ljl_global#4726.jit"
	movabs	rax, offset j_DimensionMismatch_4723
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 80], rax
	mov	rdi, qword ptr [r14 + 16]
	movabs	r14, 138020090972368
	add	r14, -84173888
	movabs	rax, offset ijl_gc_small_alloc
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 80], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_87:                               # %L1119
	movabs	rdi, offset ".Ljl_global#4724.jit"
	movabs	rax, offset j_DimensionMismatch_4723
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 80], rax
	mov	rdi, qword ptr [r14 + 16]
	movabs	r14, 138020090972368
	add	r14, -84173888
	movabs	rax, offset ijl_gc_small_alloc
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 80], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_91:                               # %L157
	movabs	rdi, offset ".Ljl_global#4707.jit"
	movabs	rax, offset j_ArgumentError_4706
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 80], rax
	mov	rdi, qword ptr [r14 + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 138020090972368
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 80], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_86:                               # %L1113
	movabs	rdi, offset ".Ljl_global#4721.jit"
	movabs	rax, offset j_ArgumentError_4706
	vzeroupper
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 80], rax
	mov	rax, qword ptr [rbp - 136]      # 8-byte Reload
	mov	rdi, qword ptr [rax + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 138020090972368
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 80], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.Lfunc_end0:
	.size	"julia_fused_softmax_cross_entropy!_4703", .Lfunc_end0-"julia_fused_softmax_cross_entropy!_4703"
                                        # -- End function
	.type	".L+Core.Float64#4705",@object  # @"+Core.Float64#4705"
	.section	.lrodata,"al",@progbits
	.p2align	3, 0x0
".L+Core.Float64#4705":
	.quad	".L+Core.Float64#4705.jit"
	.size	".L+Core.Float64#4705", 8

	.type	".L_j_const#2",@object          # @"_j_const#2"
	.p2align	3, 0x0
".L_j_const#2":
	.zero	16
	.quad	0x3f7fe02a6b200000              # double 0.0077821404429414542
	.quad	0xbd6f30ee07912df9              # double -8.8650529172672474E-13
	.quad	0x3f8fc0a8b1000000              # double 0.015504186536418274
	.quad	0xbd5fe0e183092c59              # double -4.5301989413649349E-13
	.quad	0x3f97b91b07d80000              # double 0.023167059282059199
	.quad	0xbd62772ab6c0559c              # double -5.2482094792956443E-13
	.quad	0x3f9f829b0e780000              # double 0.03077165866670839
	.quad	0x3d2980267c7e09e4              # double 4.5298142577909288E-14
	.quad	0x3fa39e87ba000000              # double 0.038318864302709699
	.quad	0xbd642a056fea4dfd              # double -5.7309948330766312E-13
	.quad	0x3fa77458f6340000              # double 0.045809536031811149
	.quad	0xbd62303b9cb0d5e1              # double -5.1694569288122203E-13
	.quad	0x3fab42dd71180000              # double 0.053244514518155484
	.quad	0x3d671bec28d14c7e              # double 6.5679933689852177E-13
	.quad	0x3faf0a30c0100000              # double 0.060624621815804858
	.quad	0x3d662a6617cc9717              # double 6.2998481993833114E-13
	.quad	0x3fb16536eea40000              # double 0.067950661908980692
	.quad	0xbd60a3e2f3b47d18              # double -4.7294241091663291E-13
	.quad	0x3fb341d7961c0000              # double 0.075223421237751609
	.quad	0xbd4717b6b33e44f8              # double -1.6408301585598662E-13
	.quad	0x3fb51b073f060000              # double 0.082443669210988446
	.quad	0x3d383f69278e686a              # double 8.6145129360878144E-14
	.quad	0x3fb6f0d28ae60000              # double 0.089612158690215437
	.quad	0xbd62968c836cc8c2              # double -5.2830505308081437E-13
	.quad	0x3fb8c345d6320000              # double 0.096729626458909478
	.quad	0xbd5937c294d2f567              # double -3.5836667430094137E-13
	.quad	0x3fba926d3a4a0000              # double 0.10379679368088546
	.quad	0x3d6aac6ca17a4554              # double 7.5810739230163764E-13
	.quad	0x3fbc5e548f5c0000              # double 0.11081436634049169
	.quad	0xbd4c5e7514f4083f              # double -2.0157368416016215E-13
	.quad	0x3fbe27076e2a0000              # double 0.11778303565552051
	.quad	0x3d6e5cbd3d50fffc              # double 8.6294740429694376E-13
	.quad	0x3fbfec9131dc0000              # double 0.12470347850103281
	.quad	0xbd354555d1ae6607              # double -7.5569206874513369E-14
	.quad	0x3fc0d77e7cd10000              # double 0.13157635778952681
	.quad	0xbd6c69a65a23a170              # double -8.0753734953584353E-13
	.quad	0x3fc1b72ad52f0000              # double 0.13840232285838283
	.quad	0x3d69e80a41811a39              # double 7.3630435770870513E-13
	.quad	0x3fc29552f8200000              # double 0.14518200984457508
	.quad	0xbd35b967f4471dfc              # double -7.7180013368280985E-14
	.quad	0x3fc371fc201f0000              # double 0.15191604202664166
	.quad	0xbd6c22f10c9a4ea8              # double -7.9968716077437581E-13
	.quad	0x3fc44d2b6ccb0000              # double 0.15860503017574956
	.quad	0x3d6f4799f4f6543e              # double 8.8902234397246627E-13
	.quad	0x3fc526e5e3a20000              # double 0.16524957289584563
	.quad	0xbd62f21746ff8a47              # double -5.3846826187882324E-13
	.quad	0x3fc5ff3070a80000              # double 0.17185025692742784
	.quad	0xbd6b0b0de3077d7e              # double -7.6861342240181686E-13
	.quad	0x3fc6d60fe71a0000              # double 0.17840765747314435
	.quad	0xbd56f1b955c4d1da              # double -3.2605717931058157E-13
	.quad	0x3fc7ab8902110000              # double 0.18492233849428885
	.quad	0xbd537b720e4a694b              # double -2.7685884310448306E-13
	.quad	0x3fc87fa065210000              # double 0.19139485300001979
	.quad	0xbd5b77b7effb7f41              # double -3.903387893794952E-13
	.quad	0x3fc9525a9cf40000              # double 0.1978257433293038
	.quad	0x3d65ad1d904c1d4e              # double 6.1607557755887233E-13
	.quad	0x3fca23bc1fe30000              # double 0.20421554142922105
	.quad	0xbd62a739b23b93e1              # double -5.3015651600602597E-13
	.quad	0x3fcaf3c94e810000              # double 0.21056476910780475
	.quad	0xbd600349cc67f9b2              # double -4.5511242277478202E-13
	.quad	0x3fcbc286742e0000              # double 0.21687393830143264
	.quad	0xbd6cca75818c5dbc              # double -8.1828532927377834E-13
	.quad	0x3fcc8ff7c79b0000              # double 0.22314355131493357
	.quad	0xbd697794f689f843              # double -7.2381899217496811E-13
	.quad	0x3fcd5c216b500000              # double 0.22937410106533207
	.quad	0xbd611ba91bbca682              # double -4.8624000153837899E-13
	.quad	0x3fce27076e2b0000              # double 0.23556607131286
	.quad	0xbd3a342c2af0003c              # double -9.3094594951968895E-14
	.quad	0x3fcef0adcbdc0000              # double 0.24171993688651128
	.quad	0x3d664d948637950e              # double 6.3389073689975532E-13
	.quad	0x3fcfb9186d5e0000              # double 0.24783616390413954
	.quad	0x3d5f1546aaa3361c              # double 4.4171755371315547E-13
	.quad	0x3fd0402594b50000              # double 0.25391520998164196
	.quad	0xbd67df928ec217a5              # double -6.7852084959705884E-13
	.quad	0x3fd0a324e2738000              # double 0.25995752443668607
	.quad	0x3d50e35f73f7a018              # double 2.3999540484211735E-13
	.quad	0x3fd1058bf9ae8000              # double 0.2659635484978935
	.quad	0xbd6a9573b02faa5a              # double -7.5555694002837419E-13
	.quad	0x3fd1675cabab8000              # double 0.27193371548310097
	.quad	0x3d630701ce63eab9              # double 5.407904186145515E-13
	.quad	0x3fd1c898c1698000              # double 0.2778684510030871
	.quad	0x3d59fafbc68e7540              # double 3.6920375082080089E-13
	.quad	0x3fd22941fbcf8000              # double 0.28376817313073843
	.quad	0xbd3a6976f5eb0963              # double -9.3834172236637E-14
	.quad	0x3fd2895a13de8000              # double 0.28963329258294834
	.quad	0x3d3a8d7ad24c13f0              # double 9.4333981895126903E-14
	.quad	0x3fd2e8e2bae10000              # double 0.29546421289342106
	.quad	0x3d5d309c2cc91a85              # double 4.1481318704258568E-13
	.quad	0x3fd347dd9a988000              # double 0.3012613305781997
	.quad	0xbd25594dd4c58092              # double -3.7923164802093147E-14
	.quad	0x3fd3a64c55698000              # double 0.30702503529573733
	.quad	0xbd6d0b1c68651946              # double -8.2546313872500399E-13
	.quad	0x3fd4043086868000              # double 0.31275571000333002
	.quad	0x3d63f1de86093efa              # double 5.668653582900739E-13
	.quad	0x3fd4618bc21c8000              # double 0.31845373111900699
	.quad	0xbd609ec17a426426              # double -4.7237278219863674E-13
	.quad	0x3fd4be5f95778000              # double 0.32411946865431673
	.quad	0xbd3d7c92cd9ad824              # double -1.0475750058776541E-13
	.quad	0x3fd51aad872e0000              # double 0.32975328637257917
	.quad	0xbd3f4bd8db0a7cc1              # double -1.1118671389559323E-13
	.quad	0x3fd5767717458000              # double 0.33535554192167183
	.quad	0xbd62c9d5b2a49af9              # double -5.3399892920032968E-13
	.quad	0x3fd5d1bdbf580000              # double 0.34092658697045408
	.quad	0x3d4394a11b1c1ee4              # double 1.3912841212197566E-13
	.quad	0x3fd62c82f2ba0000              # double 0.34646676734701032
	.quad	0xbd6c356848506ead              # double -8.0173727139720183E-13
	.quad	0x3fd686c81e9b0000              # double 0.35197642315688427
	.quad	0x3d54aec442be1015              # double 2.9391859187648001E-13
	.quad	0x3fd6e08eaa2b8000              # double 0.35745588892132218
	.quad	0x3d60f1c609c98c6c              # double 4.8158961117232054E-13
	.quad	0x3fd739d7f6bc0000              # double 0.36290549369005021
	.quad	0xbd67fcb18ed9d603              # double -6.8175394063253273E-13
	.quad	0x3fd792a55fdd8000              # double 0.36832556115950865
	.quad	0xbd6c2ec1f512dc03              # double -8.0099900554324914E-13
	.quad	0x3fd7eaf83b828000              # double 0.37371640979290532
	.quad	0x3d67e1b259d2f3da              # double 6.7875668231587062E-13
	.quad	0x3fd842d1da1e8000              # double 0.37907835293481185
	.quad	0x3d462e927628cbc2              # double 1.5761203773969435E-13
	.quad	0x3fd89a3386c18000              # double 0.38441169891120808
	.quad	0xbd6ed2a52c73bf78              # double -8.7603759907748743E-13
	.quad	0x3fd8f11e87368000              # double 0.38971675114044046
	.quad	0xbd5d3881e8962a96              # double -4.1525158063436121E-13
	.quad	0x3fd947941c210000              # double 0.39499380824054242
	.quad	0x3d56faba4cdd147d              # double 3.2655698896907146E-13
	.quad	0x3fd99d9581180000              # double 0.40024316412745975
	.quad	0xbd5f753456d113b8              # double -4.4704265010452445E-13
	.quad	0x3fd9f323ecbf8000              # double 0.40546510810781911
	.quad	0x3d584bf2b68d766f              # double 3.4527647952039771E-13
	.quad	0x3fda484090e58000              # double 0.41065992498442938
	.quad	0x3d6d8515fe535b87              # double 8.3900507785183073E-13
	.quad	0x3fda9cec9a9a0000              # double 0.4158278951435932
	.quad	0x3d40931a909fea5e              # double 1.1776978751369214E-13
	.quad	0x3fdaf12932478000              # double 0.42096929464423738
	.quad	0xbd3e53bb31eed7a9              # double -1.0774341461609579E-13
	.quad	0x3fdb44f77bcc8000              # double 0.42608439531068143
	.quad	0x3d4ec5197ddb55d3              # double 2.186334329321591E-13
	.quad	0x3fdb985896930000              # double 0.43117346481813001
	.quad	0x3d50fb598fb14f89              # double 2.4132639491333131E-13
	.quad	0x3fdbeb4d9da70000              # double 0.4362367667745275
	.quad	0x3d5b7bf7861d37ac              # double 3.9057462209830702E-13
	.quad	0x3fdc3dd7a7cd8000              # double 0.44127456080423144
	.quad	0x3d66a6b9d9e0a5bd              # double 6.4378790973732069E-13
	.quad	0x3fdc8ff7c79a8000              # double 0.44628710262804816
	.quad	0x3d5a21ac25d81ef3              # double 3.7135141919592021E-13
	.quad	0x3fdce1af0b860000              # double 0.45127464413963025
	.quad	0xbd48290905a86aa6              # double -1.7166921336082432E-13
	.quad	0x3fdd32fe7e010000              # double 0.45623743348187418
	.quad	0xbd542a9e21373414              # double -2.8658285157914353E-13
	.quad	0x3fdd83e7258a0000              # double 0.4611757151214988
	.quad	0x3d679f2828add176              # double 6.7136927913846011E-13
	.quad	0x3fddd46a04c20000              # double 0.46608972992544295
	.quad	0xbd6dafa08cecadb1              # double -8.4372810408712757E-13
	.quad	0x3fde24881a7c8000              # double 0.47097971521907311
	.quad	0xbd53d9e34270ba6b              # double -2.8210143846181269E-13
	.quad	0x3fde744261d68000              # double 0.47584590486985689
	.quad	0x3d3e1f8df68dbcf3              # double 1.0701931762114255E-13
	.quad	0x3fdec399d2468000              # double 0.48068852934557071
	.quad	0x3d49802eb9dca7e7              # double 1.8119346366441111E-13
	.quad	0x3fdf128f5faf0000              # double 0.4855078157816024
	.quad	0x3d3bb2cd720ec44c              # double 9.8404652782326269E-14
	.quad	0x3fdf6123fa700000              # double 0.49030398804461583
	.quad	0x3d645630a2b61e5b              # double 5.7800319894540277E-13
	.quad	0x3fdfaf588f790000              # double 0.49507726679803454
	.quad	0xbd49c24ca098362b              # double -1.8302857356041668E-13
	.quad	0x3fdffd2e08580000              # double 0.4998278695566114
	.quad	0xbd46cf54d05f9367              # double -1.620740015674495E-13
	.quad	0x3fe02552a5a5c000              # double 0.50455601075191225
	.quad	0x3d60fec69c695d7f              # double 4.8303314949553202E-13
	.quad	0x3fe04bdf9da94000              # double 0.50926190179052355
	.quad	0xbd692d9a033eff75              # double -7.1560553172382117E-13
	.quad	0x3fe0723e5c1cc000              # double 0.5139457511013461
	.quad	0x3d6f404e57963891              # double 8.8821239518571854E-13
	.quad	0x3fe0986f4f574000              # double 0.51860776420835464
	.quad	0xbd55be8dc04ad601              # double -3.0900580513238243E-13
	.quad	0x3fe0be72e4254000              # double 0.5232481437651586
	.quad	0xbd657d49676844cc              # double -6.1076551972851495E-13
	.quad	0x3fe0e44985d1c000              # double 0.52786708962048579
	.quad	0x3d5917edd5cbbd2d              # double 3.565996966334783E-13
	.quad	0x3fe109f39e2d4000              # double 0.53246479886911402
	.quad	0x3d592dfbc7d93617              # double 3.5782396591276384E-13
	.quad	0x3fe12f7195940000              # double 0.53704146589734592
	.quad	0xbd6043acfedce638              # double -4.6226087001544577E-13
	.quad	0x3fe154c3d2f4c000              # double 0.54159728243212157
	.quad	0x3d65e9a98f33a396              # double 6.2279762917225153E-13
	.quad	0x3fe179eabbd88000              # double 0.54613243759740726
	.quad	0x3d69a0bfc60e6fa0              # double 7.2838947272065736E-13
	.quad	0x3fe19ee6b467c000              # double 0.55064711795239418
	.quad	0x3d52dd98b97baef0              # double 2.6809646615211672E-13
	.quad	0x3fe1c3b81f714000              # double 0.5551415075406112
	.quad	0xbd3eda1b58389902              # double -1.0960825046059278E-13
	.quad	0x3fe1e85f5e704000              # double 0.55961578793539957
	.quad	0x3d1a07bd8b34be7c              # double 2.3119493838005378E-14
	.quad	0x3fe20cdcd192c000              # double 0.56407013828538766
	.quad	0xbd64926cafc2f08a              # double -5.8469058005299245E-13
	.quad	0x3fe23130d7bec000              # double 0.56850473535268975
	.quad	0xbd17afa4392f1ba7              # double -2.1037482511444942E-14
	.quad	0x3fe2555bce990000              # double 0.57291975356201874
	.quad	0xbd506987f78a4a5e              # double -2.3323182945587408E-13
	.quad	0x3fe2795e1289c000              # double 0.57731536503524694
	.quad	0xbd5dca290f81848d              # double -4.2333694288141915E-13
	.quad	0x3fe29d37fec2c000              # double 0.58169173963506182
	.quad	0xbd5eea6f465268b4              # double -4.3933937969737843E-13
	.quad	0x3fe2c0e9ed448000              # double 0.58604904500316479
	.quad	0x3d5d1772f5386374              # double 4.1341647073835564E-13
	.quad	0x3fe2e47436e40000              # double 0.59038744660210796
	.quad	0x3d334202a10c3491              # double 6.8417636415914666E-14
	.quad	0x3fe307d7334f0000              # double 0.59470710774621693
	.quad	0x3d60be1fb590a1f5              # double 4.7585534004430638E-13
	.quad	0x3fe32b1339120000              # double 0.5990081896452466
	.quad	0x3d6d71320556b67b              # double 8.3679678674757694E-13
	.quad	0x3fe34e289d9d0000              # double 0.6032908514389419
	.quad	0xbd6e2ce9146d277a              # double -8.5763734646658639E-13
	.quad	0x3fe37117b5474000              # double 0.60755525022432266
	.quad	0x3d4ed71774092113              # double 2.1913281229340092E-13
	.quad	0x3fe393e0d3564000              # double 0.61180154110661533
	.quad	0xbd65e6563bbd9fc9              # double -6.2242842536431147E-13
	.quad	0x3fe3b6844a000000              # double 0.61602987721562386
	.quad	0xbd3eea838909f3d3              # double -1.098359432543843E-13
	.quad	0x3fe3d9026a714000              # double 0.62024040975120442
	.quad	0x3d66faa404263d0b              # double 6.5310431377633653E-13
	.quad	0x3fe3fb5b84d18000              # double 0.6244332880123693
	.quad	0xbd60bda4b162afa3              # double -4.7580199021710766E-13
	.quad	0x3fe41d8fe8468000              # double 0.62860865942275268
	.quad	0xbd5aa33736867a17              # double -3.785425126545704E-13
	.quad	0x3fe43f9fe2f9c000              # double 0.63276666957062844
	.quad	0x3d5ccef4e4f736c2              # double 4.0939233218678666E-13
	.quad	0x3fe4618bc21c4000              # double 0.63690746223619499
	.quad	0x3d6ec27d0b7b37b3              # double 8.7424383914858289E-13
	.quad	0x3fe48353d1ea8000              # double 0.64103117942067911
	.quad	0x3d51bee7abd17660              # double 2.5218188456842881E-13
	.quad	0x3fe4a4f85db04000              # double 0.64513796137362078
	.quad	0xbd244fdd840b8591              # double -3.6081313604225574E-14
	.quad	0x3fe4c679afcd0000              # double 0.649227946625615
	.quad	0xbd61c64e971322ce              # double -5.0518555924280898E-13
	.quad	0x3fe4e7d811b74000              # double 0.65330127201195864
	.quad	0x3d6bb09cb0985646              # double 7.8699403323355323E-13
	.quad	0x3fe50913cc018000              # double 0.65735807270903024
	.quad	0xbd6794b434c5a4f5              # double -6.7020876961949064E-13
	.quad	0x3fe52a2d265bc000              # double 0.66139848224520392
	.quad	0x3d46abb9df22bc57              # double 1.6108575753932459E-13
	.quad	0x3fe54b2467998000              # double 0.66542263254450518
	.quad	0x3d6497a915428b44              # double 5.8527188436251511E-13
	.quad	0x3fe56bf9d5b40000              # double 0.66943065394298173
	.quad	0xbd58cd7dc73bd194              # double -3.5246757297904794E-13
	.quad	0x3fe58cadb5cd8000              # double 0.67342267521235044
	.quad	0xbd49db3db43689b4              # double -1.8372084495629058E-13
	.quad	0x3fe5ad404c358000              # double 0.67739882359092007
	.quad	0x3d6f2cfb29aaa5f0              # double 8.8606689813494916E-13
	.quad	0x3fe5cdb1dc6c0000              # double 0.68135922480723821
	.quad	0x3d67648cf6e3c5d7              # double 6.6486268071468701E-13
	.quad	0x3fe5ee02a9240000              # double 0.6853040030982811
	.quad	0x3d667570d6095fd2              # double 6.3831615170646517E-13
	.quad	0x3fe60e32f4478000              # double 0.68923328123855754
	.quad	0x3d51b194f912b417              # double 2.5144230728376075E-13
	.quad	0x3fe62e42fefa4000              # double 0.6931471805601177
	.quad	0xbd48432a1b0e2634              # double -1.7239444525614835E-13
	.size	".L_j_const#2", 2064

.set ".Ljl_global#4721.jit", 138019322164208
	.size	".Ljl_global#4721.jit", 8
.set ".Ljl_global#4707.jit", 138019322164256
	.size	".Ljl_global#4707.jit", 8
.set ".Ljl_global#4722.jit", 138019322164320
	.size	".Ljl_global#4722.jit", 8
.set ".Ljl_global#4724.jit", 138019322164368
	.size	".Ljl_global#4724.jit", 8
.set ".Ljl_global#4726.jit", 138019322164432
	.size	".Ljl_global#4726.jit", 8
.set ".Ljl_global#4727.jit", 138019322164496
	.size	".Ljl_global#4727.jit", 8
.set ".Ljl_global#4728.jit", 138019322164544
	.size	".Ljl_global#4728.jit", 8
.set ".Ljl_sym#log#4719.jit", 138019928039448
	.size	".Ljl_sym#log#4719.jit", 8
.set ".L+Main.Base.DimensionMismatch#4725.jit", 138020006798480
	.size	".L+Main.Base.DimensionMismatch#4725.jit", 8
.set ".L+Core.ArgumentError#4708.jit", 138020090972368
	.size	".L+Core.ArgumentError#4708.jit", 8
.set ".L+Core.Float64#4705.jit", 138020091548528
	.size	".L+Core.Float64#4705.jit", 8
	.section	".note.GNU-stack","",@progbits
